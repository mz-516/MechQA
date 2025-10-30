# ----------------------- IMPORTS & SETUP ----------------------
import os
import torch
import numpy as np
import collections
import evaluate
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    default_data_collator,
    get_scheduler,
)
from accelerate import Accelerator
from tqdm.auto import tqdm # Use tqdm.auto for better notebook compatibility


# ----------------------- CONFIGURATION ----------------------
class TrainingConfig:
    model_checkpoint = "bert-base-cased"
    output_dir = "bert-finetuned-mechqa-accelerate-2"
    train_file = "../dataset_example/train_sample.json"
    validation_file = "../dataset_example/val_sample.json"
    max_length = 256 #384
    stride = 128
    batch_size = 32 #16
    learning_rate = 3.16e-5 #2e-5
    weight_decay = 0.0031026 # 0.01
    num_train_epochs = 3
    n_best = 20
    max_answer_length = 30
    mixed_precision = "fp16" # "no", "fp16", "bf16"
    wandb_project = "mechqa-bert-finetuning"

config = TrainingConfig()


# ----------------------- DATASET PREPARATION ----------------------
print("Loading and preprocessing data...")
data_files = {
    "train": config.train_file,
    "validation": config.validation_file,
}
raw_datasets = load_dataset("json", data_files=data_files)
tokenizer = AutoTokenizer.from_pretrained(config.model_checkpoint)

# --- Preprocessing Functions (largely unchanged, with added comments) ---
def preprocess_training_examples(examples):
    questions = [q.strip() for q in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=config.max_length,
        truncation="only_second",
        stride=config.stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    offset_mapping = inputs.pop("offset_mapping")
    sample_map = inputs.pop("overflow_to_sample_mapping")
    answers = examples["answers"]
    start_positions = []
    end_positions = []

    for i, offset in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])
        sequence_ids = inputs.sequence_ids(i)

        idx = 0
        while sequence_ids[idx] != 1:
            idx += 1
        context_start = idx
        while sequence_ids[idx] == 1:
            idx += 1
        context_end = idx - 1

        if offset[context_start][0] > start_char or offset[context_end][1] < end_char:
            start_positions.append(0)
            end_positions.append(0)
        else:
            idx = context_start
            while idx <= context_end and offset[idx][0] <= start_char:
                idx += 1
            start_positions.append(idx - 1)

            idx = context_end
            while idx >= context_start and offset[idx][1] >= end_char:
                idx -= 1
            end_positions.append(idx + 1)

    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs

def preprocess_validation_examples(examples):
    questions = [q.strip() for q in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=config.max_length,
        truncation="only_second",
        stride=config.stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_map = inputs.pop("overflow_to_sample_mapping")
    example_ids = []

    for i in range(len(inputs["input_ids"])):
        sample_idx = sample_map[i]
        example_ids.append(examples["id"][sample_idx])
        sequence_ids = inputs.sequence_ids(i)
        offset = inputs["offset_mapping"][i]
        inputs["offset_mapping"][i] = [
            o if sequence_ids[k] == 1 else None for k, o in enumerate(offset)
        ]

    inputs["example_id"] = example_ids
    return inputs

train_dataset = raw_datasets["train"].map(
    preprocess_training_examples,
    batched=True,
    remove_columns=raw_datasets["train"].column_names,
)
validation_dataset = raw_datasets["validation"].map(
    preprocess_validation_examples,
    batched=True,
    remove_columns=raw_datasets["validation"].column_names,
)


# ----------------------- EVALUATION FUNCTION ----------------------
metric = evaluate.load("squad")

def compute_metrics(start_logits, end_logits, features, examples):
    example_to_features = collections.defaultdict(list)
    for idx, feature in enumerate(features):
        example_to_features[feature["example_id"]].append(idx)

    predicted_answers = []
    for example in tqdm(examples, desc="Evaluating"):
        example_id = example["id"]
        context = example["context"]
        answers = []

        for feature_index in example_to_features[example_id]:
            start_logit = start_logits[feature_index]
            end_logit = end_logits[feature_index]
            offsets = features[feature_index]["offset_mapping"]

            start_indexes = np.argsort(start_logit)[-1 : -config.n_best - 1 : -1].tolist()
            end_indexes = np.argsort(end_logit)[-1 : -config.n_best - 1 : -1].tolist()
            for start_index in start_indexes:
                for end_index in end_indexes:
                    if offsets[start_index] is None or offsets[end_index] is None:
                        continue
                    if (end_index < start_index or end_index - start_index + 1 > config.max_answer_length):
                        continue
                    answer = {
                        "text": context[offsets[start_index][0] : offsets[end_index][1]],
                        "logit_score": start_logit[start_index] + end_logit[end_index],
                    }
                    answers.append(answer)
        if len(answers) > 0:
            best_answer = max(answers, key=lambda x: x["logit_score"])
            predicted_answers.append({"id": example_id, "prediction_text": best_answer["text"]})
        else:
            predicted_answers.append({"id": example_id, "prediction_text": ""})

    theoretical_answers = [{"id": ex["id"], "answers": ex["answers"]} for ex in examples]
    return metric.compute(predictions=predicted_answers, references=theoretical_answers)


# ----------------------- TRAINING SETUP ----------------------
print("Setting up training components...")
# Set format for PyTorch
train_dataset.set_format("torch")
validation_set = validation_dataset.remove_columns(["example_id", "offset_mapping"])
validation_set.set_format("torch")

# Dataloaders
train_dataloader = DataLoader(
    train_dataset,
    shuffle=True,
    collate_fn=default_data_collator,
    batch_size=config.batch_size,
)
eval_dataloader = DataLoader(
    validation_set, collate_fn=default_data_collator, batch_size=config.batch_size
)

# Model and Optimizer
model = AutoModelForQuestionAnswering.from_pretrained(config.model_checkpoint)
optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

# --- Accelerator with logging ---
# To use wandb, run `pip install wandb` and `wandb login` first.
# You can also use "tensorboard"
accelerator = Accelerator(mixed_precision=config.mixed_precision, log_with="wandb")

# Prepare for distributed training
model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
    model, optimizer, train_dataloader, eval_dataloader
)

# Initialize tracker on the main process
if accelerator.is_main_process:
    # This will create a run in your wandb account and log the config
    accelerator.init_trackers(config.wandb_project, config=vars(config))


# Scheduler
num_update_steps_per_epoch = len(train_dataloader)
num_training_steps = config.num_train_epochs * num_update_steps_per_epoch
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps,
)

# ----------------------- TRAINING LOOP ----------------------
print("Starting training...")
progress_bar = tqdm(range(num_training_steps), disable=not accelerator.is_local_main_process)
global_step = 0

for epoch in range(config.num_train_epochs):
    # --- Training Phase ---
    model.train()
    for step, batch in enumerate(train_dataloader):
        outputs = model(**batch)
        loss = outputs.loss
        accelerator.backward(loss)

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        # --- LOGGING THE LOSS (THE FIX!) ---
        if accelerator.is_main_process:
            # Log the loss to wandb/tensorboard
            accelerator.log({"train_loss": loss.item()}, step=global_step)
            # Update the progress bar description to show the current loss
            progress_bar.set_description(f"Epoch {epoch} | Loss: {loss.item():.4f}")

        progress_bar.update(1)
        global_step += 1


    # --- Evaluation Phase ---
    model.eval()
    start_logits = []
    end_logits = []
    accelerator.print(f"\n--- Starting evaluation for epoch {epoch} ---")
    for batch in eval_dataloader:
        with torch.no_grad():
            outputs = model(**batch)
        start_logits.append(accelerator.gather(outputs.start_logits).cpu().numpy())
        end_logits.append(accelerator.gather(outputs.end_logits).cpu().numpy())

    start_logits = np.concatenate(start_logits)[:len(validation_dataset)]
    end_logits = np.concatenate(end_logits)[:len(validation_dataset)]

    metrics = compute_metrics(
        start_logits, end_logits, validation_dataset, raw_datasets["validation"]
    )
    # Print and log the overall metrics
    accelerator.print(f"Epoch {epoch} overall metrics: {metrics}")
    
    all_metrics_to_log = {**metrics}

    # --- Per-qa_type evaluation (Your added logic, revised for correctness and better logging) ---
    # Check if the 'qa_type' column exists before trying to evaluate on it
    if "qa_type" in raw_datasets["validation"].column_names:
        accelerator.print("--- Evaluating per question type ---")
        # Bug Fix: Correctly reference raw_datasets to get qa_types
        qa_types = sorted(list(set(raw_datasets["validation"]["qa_type"])))
        
        for qt in qa_types:
            # Filter the original validation examples by qa_type
            subset_examples = raw_datasets["validation"].filter(lambda x: x["qa_type"] == qt)
            
            if len(subset_examples) > 0:
                # Reuse the full set of logits and features, but compute metrics only on the subset
                type_metrics = compute_metrics(start_logits, end_logits, validation_dataset, subset_examples)
                accelerator.print(f"  [{qt}] -> EM: {type_metrics['exact_match']:.2f}  F1: {type_metrics['f1']:.2f}")
                
                # Improvement: Add per-type metrics to our logging dictionary
                all_metrics_to_log[f"em_{qt}"] = type_metrics['exact_match']
                all_metrics_to_log[f"f1_{qt}"] = type_metrics['f1']

    # Log all collected metrics (overall and per-type) to the tracker in one go
    if accelerator.is_main_process:
        accelerator.log(all_metrics_to_log, step=global_step)


    # --- Save Model Checkpoint ---
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    # Save to a sub-directory per epoch
    epoch_output_dir = os.path.join(config.output_dir, f"epoch_{epoch}")
    unwrapped_model.save_pretrained(epoch_output_dir, save_function=accelerator.save)
    if accelerator.is_main_process:
        tokenizer.save_pretrained(epoch_output_dir)

# --- End of Training ---
accelerator.end_training()
print("Script finished.")

