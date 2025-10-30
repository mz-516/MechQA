# ----------------------- IMPORTS & SETUP ----------------------
import os
import torch
import transformers
from datasets import load_dataset
import evaluate
from peft import PeftModel
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from accelerate import Accelerator

# ----------------------- CONFIGURATION ----------------------
class EvalConfig:
    # Model + adapter
    base_model_checkpoint = "meta-llama/Llama-3.1-8B-Instruct"
    adapter_path = "llama3"
    cache_dir = "../cache"

    # Data
    validation_file = "../dataset_example/val_sample.json"
    prompt_template = (
        "Use the following paragraph to answer the question at the end."
        "\nOnly output the answer."
        "\nParagraph:\n{context}"
        "\nQuestion:\n{question}"
    )

    # Evaluation
    per_device_eval_batch_size = 4
    max_seq_length = 1024
    max_new_tokens = 100

config = EvalConfig()

# ----------------------- INITIALIZE ACCELERATOR ----------------------
accelerator = Accelerator()
device = accelerator.device

# ----------------------- (Optional) NCCL / HPC SAFETY ----------------
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_SHM_DISABLE", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
# If needed on your system, uncomment:
# os.environ.setdefault("NCCL_IB_DISABLE", "1")
# os.environ.setdefault("NCCL_P2P_DISABLE", "1")

# ----------------------- DATASET PREPARATION ----------------------
print("Loading and preparing dataset...")
raw_datasets = load_dataset("json", data_files={"validation": config.validation_file})

# Load tokenizer from the BASE MODEL (not the adapter)
tokenizer = AutoTokenizer.from_pretrained(config.base_model_checkpoint, padding_side="left")
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

def preprocess_for_inference(example, idx):
    """Formats the user prompt, applies chat template, and tokenizes it."""
    user_prompt = config.prompt_template.format(
        context=example["context"], question=example["question"]
    )
    messages = [{"role": "user", "content": user_prompt}]
    templated_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    tokenized = tokenizer(
        templated_prompt,
        truncation=True,
        max_length=config.max_seq_length,
        return_tensors="pt",
    )
    input_ids = tokenized.input_ids.squeeze(0)
    attention_mask = tokenized.attention_mask.squeeze(0)

    example["input_ids"] = input_ids
    example["attention_mask"] = attention_mask
    # Save prompt length to slice generated tokens reliably later
    example["input_len"] = int(attention_mask.sum().item())
    # Save dataset row index for stable cross-rank metadata gathering
    example["row_idx"] = int(idx)
    return example

eval_dataset = raw_datasets["validation"].map(preprocess_for_inference, with_indices=True)
columns_to_keep = ["id", "input_ids", "attention_mask", "answers", "qa_type", "input_len", "row_idx"]
eval_dataset = eval_dataset.remove_columns([c for c in eval_dataset.column_names if c not in columns_to_keep])

# Build a local metadata table (lookups by row_idx on main process)
meta_table = [
    {
        "id": ex["id"],
        "answers": ex["answers"],
        "qa_type": ex["qa_type"],
        "input_len": ex["input_len"],
    }
    for ex in eval_dataset
]

# ----------------------- MODEL LOADING ----------------------
print(f"Loading base model: {config.base_model_checkpoint}")
nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    config.base_model_checkpoint,
    quantization_config=nf4_config,
    low_cpu_mem_usage=True,
    cache_dir=config.cache_dir,
    device_map={"": device},  # let Accelerate place later
)

print(f"Loading LoRA adapter from: {config.adapter_path}")
model = PeftModel.from_pretrained(base_model, config.adapter_path)
#model = base_model
model.eval()

# Make sure generation config has a pad id
if getattr(model.generation_config, "pad_token_id", None) is None:
    model.generation_config.pad_token_id = tokenizer.pad_token_id

# ----------------------- DATALOADER ----------------------
def custom_collate_fn(batch):
    token_inputs = [
        {k: v for k, v in b.items() if k in ["input_ids", "attention_mask"]} for b in batch
    ]
    metadata = [
        {k: v for k, v in b.items() if k not in ["input_ids", "attention_mask"]} for b in batch
    ]
    data_collator = DataCollatorForSeq2Seq(tokenizer, return_tensors="pt", padding=True)
    padded_batch = data_collator(token_inputs)
    # Gather-friendly numeric metadata
    padded_batch["row_idx"] = torch.tensor([m["row_idx"] for m in metadata], dtype=torch.long)
    return padded_batch

eval_dataloader = DataLoader(
    eval_dataset,
    batch_size=config.per_device_eval_batch_size,
    collate_fn=custom_collate_fn,
)

# Prepare model + dataloader for distributed eval
model, eval_dataloader = accelerator.prepare(model, eval_dataloader)

# ----------------------- INFERENCE & EVALUATION ----------------------
all_results = []
progress_bar = tqdm(eval_dataloader, desc="Generating Predictions", disable=not accelerator.is_main_process)

for batch in progress_bar:
    with torch.no_grad():
        generated_tokens = accelerator.unwrap_model(model).generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            max_new_tokens=config.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            synced_gpus=True,  # keeps ranks aligned
        )

    # Pad across processes before gathering to avoid shape mismatches
    generated_tokens = accelerator.pad_across_processes(
        generated_tokens, dim=1, pad_index=tokenizer.pad_token_id
    )
    gathered_tokens = accelerator.gather(generated_tokens)

    # Gather numeric row indices (works across accelerate versions)
    row_idx_all = accelerator.gather(batch["row_idx"]).tolist()

    if accelerator.is_main_process:
        for i, idx in enumerate(row_idx_all):
            meta = meta_table[idx]
            inp_len = int(meta["input_len"])

            # Slice off the prompt portion per sample
            seq_ids = gathered_tokens[i].tolist()
            gen_only_ids = seq_ids[inp_len:] if inp_len < len(seq_ids) else []
            #prediction_text = tokenizer.decode(gen_only_ids, skip_special_tokens=True).strip()
            prediction_text = tokenizer.decode(gen_only_ids, skip_special_tokens=True)
            # Drop any leading role header block that comes from the chat template
            if "assistant\n\n" in prediction_text:
                prediction_text = prediction_text.split("assistant\n\n", 1)[1]
            prediction_text = prediction_text.strip()


            all_results.append(
                {
                    "id": meta["id"],
                    "prediction_text": prediction_text,
                    "answers": meta["answers"],
                    "qa_type": meta["qa_type"],
                }
            )

# ----------------------- METRICS ----------------------
def compute_and_print_metrics(results, qa_type="Overall"):
    squad_metric = evaluate.load("squad")
    predictions = [{"id": r["id"], "prediction_text": r["prediction_text"]} for r in results]
    references = [{"id": r["id"], "answers": r["answers"]} for r in results]
    metrics = squad_metric.compute(predictions=predictions, references=references)
    print(f"--- Metrics for: {qa_type} ---")
    print(f"  Exact Match: {metrics['exact_match']:.2f}")
    print(f"  F1 Score:    {metrics['f1']:.2f}")

if accelerator.is_main_process:
    # Overall
    compute_and_print_metrics(all_results)
    # Per-type
    for qt in sorted(set(r["qa_type"] for r in all_results)):
        subset = [r for r in all_results if r["qa_type"] == qt]
        compute_and_print_metrics(subset, qa_type=qt)

accelerator.wait_for_everyone()
if accelerator.is_main_process:
    print("\nEvaluation script finished.")

