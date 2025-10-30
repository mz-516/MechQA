# ----------------------- IMPORTS & SETUP ----------------------
import os
import torch
import numpy as np
import collections
import evaluate
import wandb  # Import wandb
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
from tqdm.auto import tqdm


def train():
    """Main training function wrapped for wandb sweeps."""
    # ----------------------- CONFIGURATION & W&B INIT ----------------------
    # Initialize a wandb run. The agent will automatically pass in the hyperparams.
    wandb.init()
    # wandb.config will have the hyperparameters for this specific run
    config = wandb.config

    # Define paths and other fixed settings
    model_checkpoint = "bert-base-cased"
    output_dir = "bert-finetuned-mechqa-sweep"
    train_file = "../dataset_example/train_sample.json"
    validation_file = "../dataset_example/val_sample.json"

    train_subset_size = 18000
    validation_subset_size = 2100
    max_length = config.max_length

    stride = 128
    n_best = 20
    max_answer_length = 30
    mixed_precision = "fp16"
    wandb_project = "mechqa-bert-finetuning"  # Used by accelerator

    # ----------------------- DATASET PREPARATION ----------------------
    print("Loading and preprocessing data...")
    data_files = {
        "train": train_file,
        "validation": validation_file,
    }
    raw_datasets = load_dataset("json", data_files=data_files)

    if train_subset_size is not None:
        print(f"Using a subset of {train_subset_size} training examples for the sweep.")
        raw_datasets["train"] = raw_datasets["train"].select(range(train_subset_size)).shuffle()
    if validation_subset_size is not None:
        print(f"Using a subset of {validation_subset_size} validation examples for the sweep.")
        raw_datasets["validation"] = raw_datasets["validation"].select(range(validation_subset_size))

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    def preprocess_training_examples(examples):
        questions = [q.strip() for q in examples["question"]]
        inputs = tokenizer(
            questions,
            examples["context"],
            max_length=max_length,
            truncation="only_second",
            stride=stride,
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
            max_length=max_length,
            truncation="only_second",
            stride=stride,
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
                start_indexes = np.argsort(start_logit)[-1: -n_best - 1: -1].tolist()
                end_indexes = np.argsort(end_logit)[-1: -n_best - 1: -1].tolist()
                for start_index in start_indexes:
                    for end_index in end_indexes:
                        if offsets[start_index] is None or offsets[end_index] is None:
                            continue
                        if (end_index < start_index or end_index - start_index + 1 > max_answer_length):
                            continue
                        answer = {
                            "text": context[offsets[start_index][0]: offsets[end_index][1]],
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
        batch_size=config.batch_size,  # From sweep config
    )
    eval_dataloader = DataLoader(
        validation_set, collate_fn=default_data_collator, batch_size=config.batch_size  # From sweep config
    )

    model = AutoModelForQuestionAnswering.from_pretrained(model_checkpoint)

    # Use config.get() to provide a default value if weight_decay is not in the sweep config.
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.get('weight_decay', 0.0))

    accelerator = Accelerator(mixed_precision=mixed_precision, log_with="wandb")
    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )

    if accelerator.is_main_process:
        accelerator.init_trackers(wandb_project, config=config)

    num_update_steps_per_epoch = len(train_dataloader)
    num_training_steps = config.num_train_epochs * num_update_steps_per_epoch  # From sweep config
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

    for epoch in range(config.num_train_epochs):  # From sweep config
        model.train()
        for step, batch in enumerate(train_dataloader):
            outputs = model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            if accelerator.is_main_process:
                # Log training loss to W&B
                accelerator.log({"train_loss": loss.item()}, step=global_step)
                progress_bar.set_description(f"Epoch {epoch} | Loss: {loss.item():.4f}")

            progress_bar.update(1)
            global_step += 1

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
        accelerator.print(f"Epoch {epoch} metrics: {metrics}")
        if accelerator.is_main_process:
            # Log evaluation metrics to W&B. The sweep will use these.
            accelerator.log(metrics, step=global_step)


    accelerator.end_training()
    wandb.finish()  # Finish the wandb run
    print("Script finished.")


if __name__ == "__main__":
    train()