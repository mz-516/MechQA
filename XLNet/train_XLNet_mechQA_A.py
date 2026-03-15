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
    XLNetTokenizerFast,
    XLNetForQuestionAnsweringSimple,
    default_data_collator,
    get_scheduler,
)
from accelerate import Accelerator, DistributedDataParallelKwargs
from tqdm.auto import tqdm

# --- Environment Proxies (Keep as is if required for your system) ---
os.environ["HTTP_PROXY"] = "http://proxy.alcf.anl.gov:3128"
os.environ["HTTPS_PROXY"] = "http://proxy.alcf.anl.gov:3128"

# ----------------------- CONFIGURATION ----------------------
class TrainingConfig:
    model_checkpoint = "xlnet-base-cased"
    output_dir = "xlnet-finetuned-mechqa-accelerate"

    # Use the same data files as in the BERT MechQA script
    train_file = "/home/zzz/StressEngBert/v2/train_final_train.json"
    validation_file = "/home/zzz/StressEngBert/v2/val_final_train.json"

    # Match BERT hyperparameters for fair comparison
    max_length = 256 #384
    stride = 128
    batch_size = 32 #16
    learning_rate = 3.16e-5 #2e-5
    weight_decay = 0.0031026 # 0.01
    num_train_epochs = 3
    n_best = 20
    max_answer_length = 30
    mixed_precision = "fp16" # "no", "fp16", "bf16"

    # wandb project name for XLNet MechQA
    wandb_project = "mechqa-xlnet-finetuning"

config = TrainingConfig()

# ----------------------- DATASET PREPARATION ----------------------
print("Loading and preprocessing MechQA data...")

data_files = {
    "train": config.train_file,
    "validation": config.validation_file,
}
# MechQA JSON should have SQuAD-style fields: id, question, context, answers
raw_datasets = load_dataset("json", data_files=data_files)

tokenizer = XLNetTokenizerFast.from_pretrained(config.model_checkpoint)

# ----------------------- PREPROCESSING FUNCTIONS ----------------------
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

    for i, offsets in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]

        # Assume a single answer (SQuAD/MechQA style)
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])

        # sequence_ids: 0 = question, 1 = context
        sequence_ids = inputs.sequence_ids(i)

        # Find the context span
        idx = 0
        while idx < len(sequence_ids) and sequence_ids[idx] != 1:
            idx += 1
        context_start = idx

        while idx < len(sequence_ids) and sequence_ids[idx] == 1:
            idx += 1
        context_end = idx - 1

        # If the answer is not fully inside this span
        if offsets[context_start][0] > start_char or offsets[context_end][1] < end_char:
            start_positions.append(0)
            end_positions.append(0)
            continue

        # Token start
        token_idx = context_start
        while token_idx <= context_end and offsets[token_idx][0] <= start_char:
            token_idx += 1
        start_positions.append(token_idx - 1)

        # Token end
        token_idx = context_end
        while token_idx >= context_start and offsets[token_idx][1] >= end_char:
            token_idx -= 1
        end_positions.append(token_idx + 1)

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
        # keep the original example id for mapping back
        example_ids.append(examples["id"][sample_idx])

        sequence_ids = inputs.sequence_ids(i)
        offsets = inputs["offset_mapping"][i]

        # Keep offsets only for the context tokens (sequence_id == 1)
        inputs["offset_mapping"][i] = [
            o if sequence_ids[k] == 1 else None for k, o in enumerate(offsets)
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
metric = evaluate.load("squad")  # works for any SQuAD-format QA dataset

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
                    if end_index < start_index or end_index - start_index + 1 > config.max_answer_length:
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

train_dataset.set_format("torch")
validation_set = validation_dataset.remove_columns(["example_id", "offset_mapping"])
validation_set.set_format("torch")

train_dataloader = DataLoader(
    train_dataset,
    shuffle=True,
    collate_fn=default_data_collator,
    batch_size=config.batch_size,
)
eval_dataloader = DataLoader(
    validation_set,
    collate_fn=default_data_collator,
    batch_size=config.batch_size,
)

model = XLNetForQuestionAnsweringSimple.from_pretrained(config.model_checkpoint)
optimizer = AdamW(model.parameters(), lr=config.learning_rate)

# Configure Accelerator to handle unused parameters in XLNet
ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
accelerator = Accelerator(
    mixed_precision=config.mixed_precision,
    log_with="wandb",
    kwargs_handlers=[ddp_kwargs],
)

model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
    model, optimizer, train_dataloader, eval_dataloader
)

if accelerator.is_main_process:
    accelerator.init_trackers(config.wandb_project, config=vars(config))

num_update_steps_per_epoch = len(train_dataloader)
num_training_steps = config.num_train_epochs * num_update_steps_per_epoch

# Match BERT: no LR warmup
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

        if accelerator.is_main_process:
            accelerator.log({"train_loss": loss.item()}, step=global_step)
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

        starts = accelerator.gather(outputs.start_logits).cpu().numpy()
        ends = accelerator.gather(outputs.end_logits).cpu().numpy()

        start_logits.append(starts)
        end_logits.append(ends)

    start_logits = np.concatenate(start_logits)[: len(validation_dataset)]
    end_logits = np.concatenate(end_logits)[: len(validation_dataset)]

    metrics = compute_metrics(
        start_logits,
        end_logits,
        validation_dataset,
        raw_datasets["validation"],
    )

    accelerator.print(f"Epoch {epoch} overall metrics: {metrics}")
    if accelerator.is_main_process:
        accelerator.log(metrics, step=global_step)

    # (Optional) save per-epoch checkpoints, like in the BERT script:
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    epoch_output_dir = os.path.join(config.output_dir, f"epoch_{epoch}")
    unwrapped_model.save_pretrained(epoch_output_dir, save_function=accelerator.save)
    if accelerator.is_main_process:
        tokenizer.save_pretrained(epoch_output_dir)

# --- Save final model ---
accelerator.print("\nTraining complete. Saving final model...")
accelerator.wait_for_everyone()
unwrapped_model = accelerator.unwrap_model(model)
unwrapped_model.save_pretrained(config.output_dir, save_function=accelerator.save)

if accelerator.is_main_process:
    tokenizer.save_pretrained(config.output_dir)

accelerator.end_training()
print("Script finished.")
