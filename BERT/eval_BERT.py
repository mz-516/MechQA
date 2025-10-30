# ----------------------- IMPORTS & SETUP ----------------------
import os
import torch
import numpy as np
import collections
import evaluate
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    default_data_collator,
)
from tqdm.auto import tqdm


# ----------------------- CONFIGURATION ----------------------
class EvalConfig:
    # IMPORTANT: Update this path to point to your saved model directory
    model_path = "bert-finetuned-mechqa-accelerate-2/epoch_2" 
    #model_path = "bert-finetuned-mechqa-accelerate"    
    validation_file = "../dataset_example/val_sample.json"
    max_length = 256 #384
    stride = 128
    batch_size = 32 #16
    n_best = 20
    max_answer_length = 30

config = EvalConfig()

# ----------------------- DEVICE SETUP ----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------------- DATA & MODEL LOADING ----------------------
print(f"Loading model and tokenizer from: {config.model_path}")
tokenizer = AutoTokenizer.from_pretrained(config.model_path)
model = AutoModelForQuestionAnswering.from_pretrained(config.model_path).to(device)

print(f"Loading validation data from: {config.validation_file}")
raw_datasets = load_dataset("json", data_files={"validation": config.validation_file})

# ----------------------- DATA PREPARATION ----------------------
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

print("Preprocessing validation data...")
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
    for example in tqdm(examples, desc="Formatting Predictions"):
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

# ----------------------- INFERENCE LOOP ----------------------
print("Running inference...")
validation_set = validation_dataset.remove_columns(["example_id", "offset_mapping"])
validation_set.set_format("torch")
eval_dataloader = DataLoader(
    validation_set, collate_fn=default_data_collator, batch_size=config.batch_size
)

start_logits = []
end_logits = []

model.eval()
for batch in tqdm(eval_dataloader, desc="Inference"):
    # Move batch to the correct device
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        outputs = model(**batch)
    
    # Move logits back to CPU to save GPU memory
    start_logits.append(outputs.start_logits.cpu().numpy())
    end_logits.append(outputs.end_logits.cpu().numpy())

start_logits = np.concatenate(start_logits)[:len(validation_dataset)]
end_logits = np.concatenate(end_logits)[:len(validation_dataset)]

# ----------------------- COMPUTE & DISPLAY METRICS ----------------------
# --- Overall Metrics ---
print("\n--- Computing Overall Metrics ---")
overall_metrics = compute_metrics(
    start_logits, end_logits, validation_dataset, raw_datasets["validation"]
)
print(f"  Exact Match: {overall_metrics['exact_match']:.2f}")
print(f"  F1 Score:    {overall_metrics['f1']:.2f}")


# --- Per-qa_type Metrics ---
if "qa_type" in raw_datasets["validation"].column_names:
    print("\n--- Computing Metrics Per Question Type ---")
    qa_types = sorted(list(set(raw_datasets["validation"]["qa_type"])))
    
    for qt in qa_types:
        subset_examples = raw_datasets["validation"].filter(lambda x: x["qa_type"] == qt, num_proc=4)
        
        if len(subset_examples) > 0:
            type_metrics = compute_metrics(start_logits, end_logits, validation_dataset, subset_examples)
            print(f"  [{qt}] -> EM: {type_metrics['exact_match']:.2f}  F1: {type_metrics['f1']:.2f}")

print("\nEvaluation script finished.")

