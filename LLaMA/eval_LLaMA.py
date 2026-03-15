# ----------------------- IMPORTS & SETUP ----------------------
import os
import csv
import re
import string
import json
import numpy as np
import torch
import torch.nn.functional as F
import evaluate
import matplotlib.pyplot as plt

from datasets import load_dataset, load_from_disk
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from peft import PeftModel
from accelerate import Accelerator
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
)

# ----------------------- CONFIGURATION ----------------------
class EvalConfig:
    # Model + adapter
    base_model_checkpoint = "meta-llama/Llama-3.1-8B-Instruct"
    adapter_path = "/home/zzz/StressEngBert/v2/llama3-0915"

    # Data
    validation_file = "/home/zzz/StressEngBert/v2/val_final_train.json"
    prompt_template = (
        "Use the following paragraph to answer the question at the end."
        "\nOnly output the answer."
        "\nParagraph:\n{context}"
        "\nQuestion:\n{question}"
    )

    # Assistant marker to strip from generation (make None to disable)
    assistant_marker = "assistant\n\n"

    # Eval / generation
    per_device_eval_batch_size = 4
    max_seq_length = 1024
    max_new_tokens = 100

    # Beam candidate set size K (paper-style generative calibration)
    num_beams = 10
    num_return_sequences = 10  # usually = num_beams

    # Temperature scaling (set to 1.0 for no scaling)
    temperature = 1.0

    # Outputs
    predictions_csv_path = "llama_eval_predictions_MechQA.csv"
    summary_csv_path = "llama_eval_summary_MechQA.csv"
    reliability_plot_path = "llama_eval_reliability_diagram_MechQA.png"
    ece_detail_path = "llama_eval_ece_details_MechQA.csv"

    # CHECKPOINT settings
    checkpoint_path = "llama_eval_checkpoint_MechQA.json"
    checkpoint_interval = 100  # Save every N batches (adjust based on speed)

    # Calibration
    ece_bins = 10  # paper commonly uses 10 bins

    # Quota-safe scratchs (HF cache + processed dataset)
    scratch_root = os.environ.get("TMPDIR", "/tmp")
    processed_dirname = "llama_eval_processed_validation_MechQA"

config = EvalConfig()

# ----------------------- ACCELERATE SETUP ----------------------
accelerator = Accelerator()
if torch.cuda.is_available():
    torch.cuda.set_device(accelerator.local_process_index)
device = accelerator.device

def p0(*args, **kwargs):
    if accelerator.is_main_process:
        print(*args, **kwargs)

# ----------------------- (Optional) NCCL / HPC SAFETY ----------------
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_SHM_DISABLE", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")

# ----------------------- CACHE DIRS (IMPORTANT FOR QUOTA) ----------------------
scratch_hf = os.path.join(config.scratch_root, "hf_cache")
os.makedirs(scratch_hf, exist_ok=True)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(scratch_hf, "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(scratch_hf, "transformers"))
os.environ.setdefault("HF_HOME", scratch_hf)

processed_path = os.path.join(config.scratch_root, config.processed_dirname)

p0(f"Using device: {device}")
p0(f"HF cache: {scratch_hf}")
p0(f"Processed dataset path: {processed_path}")
p0(f"Checkpoint path: {config.checkpoint_path}")

# ----------------------- CHECKPOINT UTILITIES ----------------------
def save_checkpoint(pred_by_row, conf_by_row, batch_idx, checkpoint_path):
    """Save checkpoint (main process only)."""
    checkpoint = {
        "predictions": pred_by_row,
        "confidences": conf_by_row,
        "last_batch_idx": batch_idx,
        "num_examples": len(pred_by_row),
    }
    # Write to temp file first, then rename (atomic operation)
    temp_path = checkpoint_path + ".tmp"
    with open(temp_path, "w") as f:
        json.dump(checkpoint, f)
    os.replace(temp_path, checkpoint_path)
    p0(f"  → Checkpoint saved at batch {batch_idx} ({len(pred_by_row)} examples)")

def load_checkpoint(checkpoint_path):
    """Load checkpoint if exists."""
    if not os.path.exists(checkpoint_path):
        return {}, {}, -1

    try:
        with open(checkpoint_path, "r") as f:
            checkpoint = json.load(f)

        # Convert string keys back to int
        pred_by_row = {int(k): v for k, v in checkpoint["predictions"].items()}
        conf_by_row = {int(k): v for k, v in checkpoint["confidences"].items()}
        last_batch = checkpoint["last_batch_idx"]

        return pred_by_row, conf_by_row, last_batch
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Warning: Corrupted checkpoint file, starting fresh. Error: {e}")
        return {}, {}, -1

# ----------------------- TEXT NORMALIZATION + CALIBRATION METRICS ----------------------
def normalize_text(s: str) -> str:
    """SQuAD-style normalization for EM / calibration."""
    if s is None:
        return ""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s

def compute_ece_with_details(confidences, corrects, n_bins=10):
    """
    Paper-style ECE with bins ((m-1)/M, m/M].
    First bin includes 0.0: [0, 1/M], then (..] for others.

    Returns:
        ece: float - Expected Calibration Error
        bin_details: list of dict - Details for each bin
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    corrects = np.asarray(corrects, dtype=np.float64)

    if len(confidences) == 0:
        return 0.0, []

    M = int(n_bins)
    bins = np.linspace(0.0, 1.0, M + 1)
    ece = 0.0
    n = len(confidences)
    bin_details = []

    for m in range(1, M + 1):
        left, right = bins[m - 1], bins[m]
        if m == 1:
            idx = np.where((confidences >= left) & (confidences <= right))[0]
        else:
            idx = np.where((confidences > left) & (confidences <= right))[0]

        if len(idx) == 0:
            bin_details.append({
                "bin_id": m,
                "bin_range": f"({left:.2f}, {right:.2f}]" if m > 1 else f"[{left:.2f}, {right:.2f}]",
                "count": 0,
                "accuracy": 0.0,
                "confidence": 0.0,
                "ece_contribution": 0.0,
            })
            continue

        bin_acc = float(np.mean(corrects[idx]))
        bin_conf = float(np.mean(confidences[idx]))
        bin_ece_contrib = (len(idx) / n) * abs(bin_acc - bin_conf)

        ece += bin_ece_contrib

        bin_details.append({
            "bin_id": m,
            "bin_range": f"({left:.2f}, {right:.2f}]" if m > 1 else f"[{left:.2f}, {right:.2f}]",
            "count": len(idx),
            "accuracy": bin_acc,
            "confidence": bin_conf,
            "ece_contribution": bin_ece_contrib,
        })

    return float(ece), bin_details

def plot_reliability_diagram(confidences, corrects, n_bins=10, save_path="reliability.png"):
    """
    Generate reliability diagram (paper Figure 1 style).

    Args:
        confidences: array of confidence scores
        corrects: array of correctness (0/1)
        n_bins: number of bins
        save_path: where to save the plot
    """
    _, bin_details = compute_ece_with_details(confidences, corrects, n_bins)

    # Extract non-empty bins
    bin_confs = [b["confidence"] for b in bin_details if b["count"] > 0]
    bin_accs = [b["accuracy"] for b in bin_details if b["count"] > 0]
    bin_counts = [b["count"] for b in bin_details if b["count"] > 0]

    if not bin_confs:
        p0("No data for reliability diagram")
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    # Plot perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')

    # Plot actual calibration with point sizes proportional to bin count
    max_count = max(bin_counts)
    sizes = [100 + 400 * (c / max_count) for c in bin_counts]

    ax.scatter(bin_confs, bin_accs, s=sizes, alpha=0.6, color='blue', edgecolors='black', linewidth=1.5)

    # Connect points
    ax.plot(bin_confs, bin_accs, 'b-', alpha=0.3, linewidth=1)

    ax.set_xlabel('Confidence', fontsize=14)
    ax.set_ylabel('Accuracy', fontsize=14)
    ax.set_title('Reliability Diagram', fontsize=16)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    ax.set_aspect('equal')

    # Add ECE text
    ece = sum(b["ece_contribution"] for b in bin_details)
    ax.text(0.05, 0.95, f'ECE = {ece:.4f}', transform=ax.transAxes,
            fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    p0(f"Reliability diagram saved to: {save_path}")

def beam_confidence_and_best_sequence(gen_out, eos_id, pad_id, K, temperature=1.0):
    """
    Generative confidence (paper-style) with FIXED token probability computation.

    CRITICAL FIX: With left padding, generated tokens are always the LAST T tokens.

    P'(Y|X) = product over generated tokens P(y_i | X, y_<i)
    Normalize over candidate set I of size K:
        P_hat(Y|X) = P'(Y|X) / sum_{Y' in I} P'(Y'|X)

    Implementation: softmax over summed log-probs across beams with temperature scaling.

    Args:
        gen_out: generation output with sequences and scores
        eos_id: EOS token id
        pad_id: PAD token id
        K: number of beams/candidates
        temperature: temperature for calibration (default 1.0 = no scaling)

    Returns:
        best_seq:  LongTensor [batch, total_len]
        best_conf: FloatTensor [batch]  (P_hat of selected best beam)
    """
    sequences = gen_out.sequences          # [batch*K, total_len]
    scores = list(gen_out.scores)          # length T; each [batch*K, vocab]
    rows = sequences.size(0)
    T = len(scores)

    if T == 0:
        # Edge case: no generated tokens
        batch_size = rows // K
        best_seq = sequences.view(batch_size, K, -1)[:, 0, :]
        best_conf = torch.ones(batch_size, device=sequences.device, dtype=torch.float32)
        return best_seq, best_conf

    # CRITICAL FIX: With left padding, generated tokens are always the last T tokens
    gen_tokens = sequences[:, -T:]  # [rows, T]

    # Initialize tracking
    active = torch.ones(rows, dtype=torch.bool, device=sequences.device)
    logp_sum = torch.zeros(rows, dtype=torch.float32, device=sequences.device)

    for t in range(T):
        tok = gen_tokens[:, t]  # [rows]

        step_logp = F.log_softmax(scores[t], dim=-1)  # [rows, vocab]
        tok_logp = step_logp.gather(1, tok.unsqueeze(1)).squeeze(1)  # [rows]

        # FIXED: Score all tokens WHILE active (including the EOS token itself)
        # Only skip padding tokens
        is_pad = (tok == pad_id)
        is_eos = (tok == eos_id)

        # Add log prob for active tokens (including EOS on its occurrence)
        logp_sum = logp_sum + tok_logp * active.float() * (~is_pad).float()

        # Update active: stop AFTER seeing EOS or PAD
        active = active & ~is_eos & ~is_pad

    # Apply temperature scaling before softmax
    # Group beams: [batch, K]
    if rows % K != 0:
        raise ValueError(f"Expected rows (batch*K) divisible by K. Got rows={rows}, K={K}")

    batch_size = rows // K
    logp_sum = logp_sum.view(batch_size, K)     # [batch, K]

    # Apply temperature scaling
    scaled_logp = logp_sum / temperature
    probs = F.softmax(scaled_logp, dim=1)       # [batch, K]

    best_k = torch.argmax(logp_sum, dim=1)      # [batch] - use unscaled for selection
    best_conf = probs.gather(1, best_k.unsqueeze(1)).squeeze(1)  # [batch]

    seq_grouped = sequences.view(batch_size, K, -1)  # [batch, K, total_len]
    best_seq = seq_grouped[torch.arange(batch_size, device=sequences.device), best_k, :]

    return best_seq, best_conf

# ----------------------- LOAD RAW DATASET ----------------------
p0("Loading validation data...")
raw_datasets = load_dataset("json", data_files={"validation": config.validation_file})
#raw_datasets['validation'] = raw_datasets['validation'].select(range(0,4500))

# ----------------------- TOKENIZER ----------------------
p0("Loading tokenizer (base model)...")
tokenizer = AutoTokenizer.from_pretrained(config.base_model_checkpoint, padding_side="left")
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# ----------------------- DATASET PREP (MAIN ONLY, SAVE TO DISK) ----------------------
def preprocess_for_inference(example, idx):
    """Formats prompt, applies chat template, tokenizes, stores prompt length + stable row_idx."""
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

    # Store actual (unpadded) prompt length for metadata/reference
    input_len = int(attention_mask.sum().item())

    return {
        "id": example["id"],
        "qa_type": example.get("qa_type", ""),
        "record_type": example.get("Record Type", ""),
        "answers": example["answers"],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "input_len": input_len,
        "row_idx": int(idx),
        "question": example.get("question", ""),
        "context": example.get("context", ""),
    }

if accelerator.is_main_process:
    if os.path.isdir(processed_path):
        p0("Found existing processed dataset on disk. Reusing it.")
    else:
        p0("Preprocessing validation data (main process only)...")
        eval_dataset_main = raw_datasets["validation"].map(
            preprocess_for_inference,
            with_indices=True,
            remove_columns=raw_datasets["validation"].column_names,
            num_proc=1,
        )
        p0("Saving processed dataset to disk...")
        eval_dataset_main.save_to_disk(processed_path)

accelerator.wait_for_everyone()
eval_dataset = load_from_disk(processed_path)
eval

# Build metadata lookup on main (stable by row_idx)
meta_table = [
    {
        "id": ex["id"],
        "qa_type": ex.get("qa_type", ""),
        "record_type": ex.get("record_type", ""),
        "answers": ex["answers"],
        "input_len": int(ex["input_len"]),
        "question": ex.get("question", ""),
        "context": ex.get("context", ""),
    }
    for ex in eval_dataset
]

# ----------------------- MODEL LOADING ----------------------
p0(f"Loading base model: {config.base_model_checkpoint}")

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
    cache_dir=os.environ.get("TRANSFORMERS_CACHE", None),
)

# If you want LoRA:
from peft import PeftModel
p0(f"Loading LoRA adapter from: {config.adapter_path}")
model = PeftModel.from_pretrained(base_model, config.adapter_path)
# model = base_model
model.eval()

if getattr(model.generation_config, "pad_token_id", None) is None:
    model.generation_config.pad_token_id = tokenizer.pad_token_id

# ----------------------- DATALOADER ----------------------
def custom_collate_fn(batch):
    """Collate function that preserves input_len metadata."""
    token_inputs = [
        {k: v for k, v in b.items() if k in ["input_ids", "attention_mask"]} for b in batch
    ]
    data_collator = DataCollatorForSeq2Seq(tokenizer, return_tensors="pt", padding=True)
    padded = data_collator(token_inputs)

    padded["row_idx"] = torch.tensor([int(b["row_idx"]) for b in batch], dtype=torch.long)
    padded["input_len"] = torch.tensor([int(b["input_len"]) for b in batch], dtype=torch.long)
    return padded

eval_dataloader = DataLoader(
    eval_dataset.remove_columns(
        [c for c in eval_dataset.column_names if c not in ["input_ids", "attention_mask", "row_idx", "input_len"]]
    ),
    batch_size=config.per_device_eval_batch_size,
    collate_fn=custom_collate_fn,
)

model, eval_dataloader = accelerator.prepare(model, eval_dataloader)

# ----------------------- LOAD CHECKPOINT (ALL RANKS) ----------------------
# Main process loads/creates checkpoint
if accelerator.is_main_process:
    all_pred_by_row, all_conf_by_row, last_completed_batch = load_checkpoint(config.checkpoint_path)
    if last_completed_batch >= 0:
        p0(f"Loaded checkpoint from batch {last_completed_batch} ({len(all_pred_by_row)} examples)")
        p0(f"Resuming from batch {last_completed_batch + 1}")

# Sync: ensure checkpoint is written before other ranks try to read
accelerator.wait_for_everyone()

# All ranks load the checkpoint from disk
if not accelerator.is_main_process:
    all_pred_by_row, all_conf_by_row, last_completed_batch = load_checkpoint(config.checkpoint_path)

# ----------------------- INFERENCE (DISTRIBUTED, INDEX-RECONSTRUCT) ----------------------
p0("Running generation (beam candidates + paper-style confidence)...")
p0(f"Temperature scaling: {config.temperature}")
p0(f"Starting from batch: {last_completed_batch + 1}")

progress = tqdm(
    enumerate(eval_dataloader),
    desc="Generating Predictions",
    disable=not accelerator.is_main_process,
    total=len(eval_dataloader),
    initial=last_completed_batch + 1
)

for batch_idx, batch in progress:
    # Skip already processed batches
    if batch_idx <= last_completed_batch:
        continue

    with torch.no_grad():
        gen_out = accelerator.unwrap_model(model).generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            max_new_tokens=config.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,

            # candidate set size K
            num_beams=config.num_beams,
            num_return_sequences=config.num_return_sequences,
            do_sample=False,

            output_scores=True,
            return_dict_in_generate=True,

            synced_gpus=True,
        )

        # FIXED: Simplified - don't need prompt_lens anymore
        best_seq, best_conf = beam_confidence_and_best_sequence(
            gen_out,
            eos_id=tokenizer.eos_token_id,
            pad_id=tokenizer.pad_token_id,
            K=config.num_return_sequences,
            temperature=config.temperature,
        )

    # Pad across processes to gather safely (variable last batch)
    best_seq = accelerator.pad_across_processes(best_seq, dim=1, pad_index=tokenizer.pad_token_id)
    best_conf = accelerator.pad_across_processes(best_conf, dim=0, pad_index=0.0)
    batch_input_lens = accelerator.pad_across_processes(batch["input_len"], dim=0, pad_index=0)

    # Gather
    seq_all = accelerator.gather_for_metrics(best_seq).detach().cpu()
    conf_all = accelerator.gather_for_metrics(best_conf).detach().cpu().tolist()
    idx_all = accelerator.gather_for_metrics(batch["row_idx"]).detach().cpu().tolist()
    input_lens_all = accelerator.gather_for_metrics(batch_input_lens).detach().cpu().tolist()

    if accelerator.is_main_process:
        for i, row_idx in enumerate(idx_all):
            seq_ids = seq_all[i].tolist()
            actual_prompt_len = int(input_lens_all[i])

            # Find where actual content starts (after left padding)
            first_non_pad = 0
            for j, token_id in enumerate(seq_ids):
                if token_id != tokenizer.pad_token_id:
                    first_non_pad = j
                    break

            # Extract tokens after the prompt
            gen_start = first_non_pad + actual_prompt_len
            gen_only_ids = seq_ids[gen_start:] if gen_start < len(seq_ids) else []

            pred_text = tokenizer.decode(gen_only_ids, skip_special_tokens=True)

            # Strip assistant marker if configured
            if config.assistant_marker and config.assistant_marker in pred_text:
                pred_text = pred_text.split(config.assistant_marker, 1)[1]

            pred_text = pred_text.strip()

            all_pred_by_row[int(row_idx)] = pred_text
            all_conf_by_row[int(row_idx)] = float(conf_all[i])

        # Save checkpoint periodically
        if (batch_idx + 1) % config.checkpoint_interval == 0:
            save_checkpoint(all_pred_by_row, all_conf_by_row, batch_idx, config.checkpoint_path)

accelerator.wait_for_everyone()

# Save final checkpoint
if accelerator.is_main_process:
    save_checkpoint(all_pred_by_row, all_conf_by_row, batch_idx, config.checkpoint_path)
    p0("Final checkpoint saved!")

# FIXED: Proper process synchronization - non-main ranks wait then exit gracefully
if not accelerator.is_main_process:
    accelerator.wait_for_everyone()
    exit(0)

# ----------------------- BUILD RESULTS (MAIN ONLY) ----------------------
p0("\nBuilding results table...")
all_results = []
for row_idx in range(len(eval_dataset)):
    meta = meta_table[row_idx]
    pred = all_pred_by_row.get(row_idx, "")
    conf = float(all_conf_by_row.get(row_idx, 0.0))

    all_results.append(
        {
            "id": meta["id"],
            "qa_type": meta["qa_type"],
            "record_type": meta["record_type"],
            "question": meta["question"],
            "context": meta["context"],
            "prediction_text": pred,
            "answers": meta["answers"],
            "confidence": conf,
        }
    )

# ----------------------- METRICS + ECE + OUTPUTS (MAIN ONLY) ----------------------
squad_metric = evaluate.load("squad")

def compute_metrics_ece_and_records(results):
    """Compute SQuAD metrics, ECE, and per-example records."""
    preds = [{"id": r["id"], "prediction_text": r["prediction_text"]} for r in results]
    refs = [{"id": r["id"], "answers": r["answers"]} for r in results]
    m = squad_metric.compute(predictions=preds, references=refs)

    confidences = []
    corrects = []
    records = []

    for r in results:
        gold_texts = r["answers"]["text"]
        pred = r["prediction_text"]

        norm_pred = normalize_text(pred)
        em = 0
        for gt in gold_texts:
            if normalize_text(gt) == norm_pred and norm_pred != "":
                em = 1
                break

        conf = float(r.get("confidence", 0.0))
        confidences.append(conf)
        corrects.append(em)

        records.append(
            {
                "id": r["id"],
                "qa_type": r["qa_type"],
                "record_type": r["record_type"],
                "question": r["question"],
                "context": r["context"],
                "pred_answer": pred,
                "ref_answers": " ||| ".join(gold_texts),
                "exact_match": em,
                "confidence": conf,
            }
        )

    ece, bin_details = compute_ece_with_details(confidences, corrects, n_bins=config.ece_bins)
    m["ECE"] = ece
    m["bin_details"] = bin_details
    m["confidences"] = confidences
    m["corrects"] = corrects

    return m, records

def dump_predictions_csv(records, path):
    """Write per-example predictions to CSV."""
    fieldnames = [
        "id","qa_type","record_type","question","context",
        "pred_answer","ref_answers","exact_match","confidence",
    ]
    p0(f"Writing per-example predictions to CSV: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)

def dump_ece_details_csv(bin_details, path):
    """Write ECE bin details to CSV."""
    if not bin_details:
        p0("No bin details to write")
        return

    fieldnames = ["bin_id", "bin_range", "count", "accuracy", "confidence", "ece_contribution"]
    p0(f"Writing ECE bin details to CSV: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(bin_details)

def dump_summary_csv(rows, path):
    """Write summary metrics to CSV."""
    fieldnames = ["group","name","n","exact_match","f1","ece"]
    p0(f"Writing summary metrics to CSV: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

def print_summary(rows, title, sort_by=("group", "name")):
    """Print formatted summary table."""
    if not rows:
        p0(f"\n{title}\n(no rows)")
        return

    rows = sorted(rows, key=lambda r: tuple(r[k] for k in sort_by))

    colw = {
        "group": max(len("group"), max(len(str(r["group"])) for r in rows)),
        "name":  max(len("name"),  max(len(str(r["name"])) for r in rows)),
        "n":     max(len("n"),     max(len(str(r["n"])) for r in rows)),
    }

    p0("\n" + title)
    header = (
        f"{'group'.ljust(colw['group'])}  "
        f"{'name'.ljust(colw['name'])}  "
        f"{'n'.rjust(colw['n'])}  "
        f"{'EM':>6}  {'F1':>6}  {'ECE':>8}"
    )
    p0(header)
    p0("-" * len(header))

    for r in rows:
        p0(
            f"{str(r['group']).ljust(colw['group'])}  "
            f"{str(r['name']).ljust(colw['name'])}  "
            f"{str(r['n']).rjust(colw['n'])}  "
            f"{r['exact_match']:6.2f}  "
            f"{r['f1']:6.2f}  "
            f"{r['ece']:8.4f}"
        )

def print_ece_details(bin_details):
    """Print detailed ECE breakdown by bin."""
    if not bin_details:
        p0("No bin details available")
        return

    p0("\n--- ECE Bin Details ---")
    p0(f"{'Bin':<4} {'Range':<15} {'Count':>7} {'Accuracy':>10} {'Confidence':>11} {'ECE Contrib':>12}")
    p0("-" * 75)

    total_ece = 0.0
    for b in bin_details:
        p0(f"{b['bin_id']:<4} {b['bin_range']:<15} {b['count']:>7} "
           f"{b['accuracy']:>10.4f} {b['confidence']:>11.4f} {b['ece_contribution']:>12.6f}")
        total_ece += b['ece_contribution']

    p0("-" * 75)
    p0(f"{'Total ECE:':<38} {total_ece:>12.6f}")

# ----------------------- COMPUTE AND DISPLAY RESULTS ----------------------
summary_rows = []

p0("\nComputing overall metrics...")
overall_metrics, pred_records = compute_metrics_ece_and_records(all_results)

print("\n" + "="*60)
print("OVERALL METRICS")
print("="*60)
print(f"  N:           {len(all_results)}")
print(f"  Exact Match: {overall_metrics['exact_match']:.2f}")
print(f"  F1 Score:    {overall_metrics['f1']:.2f}")
print(f"  ECE:         {overall_metrics['ECE']:.4f}")
print("="*60)

summary_rows.append(
    {
        "group": "overall",
        "name": "ALL",
        "n": len(all_results),
        "exact_match": float(overall_metrics["exact_match"]),
        "f1": float(overall_metrics["f1"]),
        "ece": float(overall_metrics["ECE"]),
    }
)

# Print and save ECE details
print_ece_details(overall_metrics["bin_details"])
dump_ece_details_csv(overall_metrics["bin_details"], config.ece_detail_path)

# Generate reliability diagram
plot_reliability_diagram(
    overall_metrics["confidences"],
    overall_metrics["corrects"],
    n_bins=config.ece_bins,
    save_path=config.reliability_plot_path
)

# Save predictions
dump_predictions_csv(pred_records, config.predictions_csv_path)

# Grouped metrics (qa_type, record_type, qa_type×record_type)
qa_types = sorted(set(r["qa_type"] for r in all_results if r["qa_type"])) if any(r["qa_type"] for r in all_results) else []
record_types = sorted(set(r["record_type"] for r in all_results if r["record_type"])) if any(r["record_type"] for r in all_results) else []

p0("\nComputing grouped metrics...")

for qt in qa_types:
    subset = [r for r in all_results if r["qa_type"] == qt]
    m, _ = compute_metrics_ece_and_records(subset)
    summary_rows.append(
        {"group":"qa_type","name":str(qt),"n":len(subset),
         "exact_match":float(m["exact_match"]), "f1":float(m["f1"]), "ece":float(m["ECE"])}
    )

for rt in record_types:
    subset = [r for r in all_results if r["record_type"] == rt]
    m, _ = compute_metrics_ece_and_records(subset)
    summary_rows.append(
        {"group":"record_type","name":str(rt),"n":len(subset),
         "exact_match":float(m["exact_match"]), "f1":float(m["f1"]), "ece":float(m["ECE"])}
    )

if qa_types and record_types:
    for qt in qa_types:
        for rt in record_types:
            subset = [r for r in all_results if r["qa_type"] == qt and r["record_type"] == rt]
            if not subset:
                continue
            m, _ = compute_metrics_ece_and_records(subset)
            summary_rows.append(
                {"group":"qa_type×record_type","name":f"{qt}×{rt}","n":len(subset),
                 "exact_match":float(m["exact_match"]), "f1":float(m["f1"]), "ece":float(m["ECE"])}
            )

print_summary(summary_rows[1:], title="--- Grouped Metrics (EM / F1 / ECE) ---")
dump_summary_csv(summary_rows, config.summary_csv_path)

print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)
print(f"Per-example predictions: {config.predictions_csv_path}")
print(f"Summary metrics:         {config.summary_csv_path}")
print(f"ECE bin details:         {config.ece_detail_path}")
print(f"Reliability diagram:     {config.reliability_plot_path}")
print(f"Checkpoint file:         {config.checkpoint_path} (can be deleted)")
print("="*60)

# ----------------------- CLEANUP DISTRIBUTED ENVIRONMENT ----------------------
# Properly cleanup to avoid hanging
import torch.distributed as dist

if torch.cuda.is_available():
    torch.cuda.synchronize()

# Destroy process group if it exists
if dist.is_initialized():
    dist.destroy_process_group()

p0("\nAll processes cleaned up. Exiting...")
