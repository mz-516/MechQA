# ----------------------- IMPORTS & SETUP ----------------------
import os
import csv
import re
import string
import collections
import numpy as np
import torch
import evaluate
import matplotlib.pyplot as plt

from datasets import load_dataset, load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    XLNetTokenizerFast,
    XLNetForQuestionAnsweringSimple,
    default_data_collator,
)
from tqdm.auto import tqdm
from accelerate import Accelerator

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ----------------------- CONFIGURATION ----------------------
class EvalConfig:
    model_path = "xlnet-finetuned-mechqa-accelerate"
    validation_file = "/home/zzz/StressEngBert/v2/val_final_train.json"

    max_length = 256
    stride = 128
    batch_size = 32

    # K in the paper (candidate set size for span-softmax confidence)
    n_best = 20
    max_answer_length = 30

    # Temperature scaling (set to 1.0 for no scaling, optimize on validation set)
    temperature = 1.0

    # Outputs
    predictions_csv_path = "xlnet_eval_predictions_MechQA.csv"
    summary_csv_path = "xlnet_eval_summary_MechQA.csv"
    reliability_plot_path = "xlnet_eval_reliability_diagram_MechQA.png"
    ece_detail_path = "xlnet_eval_ece_details_MechQA.csv"

    # Paper uses 10 bins commonly
    ece_bins = 10

    scratch_root = os.environ.get("TMPDIR", "/tmp")
    processed_dirname = "xlnet_eval_processed_validation_MechQA"

config = EvalConfig()

# ----------------------- ACCELERATE SETUP ----------------------
accelerator = Accelerator()
if torch.cuda.is_available():
    torch.cuda.set_device(accelerator.local_process_index)
device = accelerator.device

def p0(*args, **kwargs):
    if accelerator.is_main_process:
        print(*args, **kwargs)

# ----------------------- CACHE DIRS ----------------------
scratch_hf = os.path.join(config.scratch_root, "hf_cache")
os.makedirs(scratch_hf, exist_ok=True)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(scratch_hf, "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(scratch_hf, "transformers"))
os.environ.setdefault("HF_HOME", scratch_hf)

processed_path = os.path.join(config.scratch_root, config.processed_dirname)

p0(f"Using device: {device}")
p0(f"HF cache: {scratch_hf}")
p0(f"Processed dataset path: {processed_path}")

# ----------------------- MODEL + TOKENIZER ----------------------
p0(f"Loading model and tokenizer from: {config.model_path}")
tokenizer = XLNetTokenizerFast.from_pretrained(config.model_path)
model = XLNetForQuestionAnsweringSimple.from_pretrained(config.model_path).to(device)

# ----------------------- LOAD RAW DATASET ----------------------
p0(f"Loading validation data from: {config.validation_file}")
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

# Preprocess ONCE on main, save to disk, then everyone loads it.
if accelerator.is_main_process:
    if os.path.isdir(processed_path):
        p0("Found existing processed dataset on disk. Reusing it.")
    else:
        p0("Preprocessing validation data (main process only)...")
        validation_dataset_main = raw_datasets["validation"].map(
            preprocess_validation_examples,
            batched=True,
            remove_columns=raw_datasets["validation"].column_names,
            num_proc=1,
        )
        p0("Saving processed dataset to disk...")
        validation_dataset_main.save_to_disk(processed_path)

accelerator.wait_for_everyone()
validation_dataset = load_from_disk(processed_path)

# ----------------------- METRIC + HELPERS ----------------------
metric = evaluate.load("squad")

def normalize_text(s: str) -> str:
    """SQuAD-style normalization for EM calculation."""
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
        bin_details: list of dict - Details for each bin (for analysis and plotting)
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
            # First bin: [0.0, 0.1] (closed on both ends)
            idx = np.where((confidences >= left) & (confidences <= right))[0]
        else:
            # Other bins: (0.1, 0.2], (0.2, 0.3], etc.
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

    # Plot perfect calibration line (Y=X)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')

    # Plot actual calibration with point sizes proportional to bin count
    max_count = max(bin_counts)
    sizes = [100 + 400 * (c / max_count) for c in bin_counts]

    ax.scatter(bin_confs, bin_accs, s=sizes, alpha=0.6, 
               color='blue', edgecolors='black', linewidth=1.5)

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

    # Add ECE text box
    ece = sum(b["ece_contribution"] for b in bin_details)
    ax.text(0.05, 0.95, f'ECE = {ece:.4f}', transform=ax.transAxes,
            fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    p0(f"Reliability diagram saved to: {save_path}")

def span_softmax_confidence(candidates, top_k, temperature=1.0):
    """
    Paper-style extractive QA confidence with temperature scaling.

    Implementation:
    - Build candidate spans with z_ans = z_start + z_end
    - Take top-K candidates by z_ans
    - Apply temperature scaling: softmax(z_ans / τ)
    - Confidence = probability of the best candidate

    Args:
        candidates: list of {text, logit_score} dicts
        top_k: K in paper (candidate set size)
        temperature: τ for temperature scaling (default 1.0 = no scaling)

    Returns:
        best_text: str - predicted answer
        confidence: float - calibrated confidence score
    """
    if not candidates:
        return "", 0.0

    # Sort by logit score and take top-K
    candidates = sorted(candidates, key=lambda x: x["logit_score"], reverse=True)[:top_k]
    best = candidates[0]

    # Apply temperature scaling before softmax
    logits = torch.tensor([c["logit_score"] for c in candidates], dtype=torch.float32)
    probs = torch.softmax(logits / temperature, dim=0).cpu().numpy()
    confidence = float(probs[0])

    # Sanity check
    assert 0.0 <= confidence <= 1.0, f"Invalid confidence: {confidence}"

    return best["text"], confidence

def compute_metrics_and_collect(start_logits, end_logits, features, examples):
    """
    Compute SQuAD metrics, ECE, and collect per-example records.

    Returns:
        metrics_out: dict with exact_match, f1, ECE, bin_details, confidences, corrects
        per_example_records: list of dicts for CSV output
    """
    # Map example_id -> list(feature_indices)
    example_to_features = collections.defaultdict(list)
    for idx, feature in enumerate(features):
        example_to_features[feature["example_id"]].append(idx)

    predicted_answers = []
    theoretical_answers = []
    per_example_records = []

    confidences_list = []
    correct_list = []

    id_to_example = {ex["id"]: ex for ex in examples}

    for example in tqdm(examples, desc="Formatting Predictions", disable=not accelerator.is_main_process):
        example_id = example["id"]
        context = example["context"]
        candidates = []

        for feature_index in example_to_features[example_id]:
            s = start_logits[feature_index]
            e = end_logits[feature_index]
            offsets = features[feature_index]["offset_mapping"]

            # Get top start/end indices per feature
            start_indexes = np.argsort(s)[-1 : -config.n_best - 1 : -1].tolist()
            end_indexes = np.argsort(e)[-1 : -config.n_best - 1 : -1].tolist()

            for si in start_indexes:
                for ei in end_indexes:
                    if offsets[si] is None or offsets[ei] is None:
                        continue
                    if ei < si or (ei - si + 1) > config.max_answer_length:
                        continue

                    text = context[offsets[si][0] : offsets[ei][1]]
                    candidates.append(
                        {
                            "text": text,
                            "logit_score": float(s[si] + e[ei]),  # z_ans
                        }
                    )

        # Paper-style: softmax over top-K span candidates with temperature scaling
        pred_text, confidence = span_softmax_confidence(
            candidates, 
            top_k=config.n_best,
            temperature=config.temperature
        )

        predicted_answers.append({"id": example_id, "prediction_text": pred_text})

        gold_answers = id_to_example[example_id]["answers"]
        theoretical_answers.append({"id": example_id, "answers": gold_answers})
        gold_texts = gold_answers["text"]

        # Exact match check (vs any reference)
        norm_pred = normalize_text(pred_text)
        em_flag = 0
        for gt in gold_texts:
            if normalize_text(gt) == norm_pred and norm_pred != "":
                em_flag = 1
                break

        confidences_list.append(confidence)
        correct_list.append(em_flag)

        qa_type = example["qa_type"] if "qa_type" in example else ""
        record_type = example["Record Type"] if "Record Type" in example else ""

        per_example_records.append(
            {
                "id": example_id,
                "qa_type": qa_type,
                "record_type": record_type,
                "question": example["question"],
                "context": example["context"],
                "pred_answer": pred_text,
                "ref_answers": " ||| ".join(gold_texts),
                "exact_match": em_flag,
                "confidence": confidence,
            }
        )

    # Compute SQuAD metrics
    metrics_out = metric.compute(predictions=predicted_answers, references=theoretical_answers)

    # Compute ECE with detailed bin information
    ece, bin_details = compute_ece_with_details(confidences_list, correct_list, n_bins=config.ece_bins)
    metrics_out["ECE"] = ece
    metrics_out["bin_details"] = bin_details
    metrics_out["confidences"] = confidences_list
    metrics_out["corrects"] = correct_list

    return metrics_out, per_example_records

def dump_records_to_csv(records, csv_path):
    """Write per-example predictions to CSV."""
    if not records:
        p0("No records to write to per-example CSV.")
        return
    fieldnames = [
        "id","qa_type","record_type","question","context",
        "pred_answer","ref_answers","exact_match","confidence",
    ]
    p0(f"Writing per-example predictions to CSV: {csv_path}")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)

def dump_ece_details_csv(bin_details, path):
    """Write ECE bin details to CSV for analysis."""
    if not bin_details:
        p0("No bin details to write")
        return

    fieldnames = ["bin_id", "bin_range", "count", "accuracy", "confidence", "ece_contribution"]
    p0(f"Writing ECE bin details to CSV: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(bin_details)

# ----------------------- SUMMARY TABLE HELPERS ----------------------
def make_summary_row(group, name, metrics, n):
    return {
        "group": group,
        "name": name,
        "n": int(n),
        "exact_match": float(metrics["exact_match"]),
        "f1": float(metrics["f1"]),
        "ece": float(metrics["ECE"]),
    }

def print_summary_table(rows, title, sort_by=("group", "name")):
    """Print formatted summary table to console."""
    if not rows:
        p0(f"\n{title}\n(no rows)")
        return

    rows = sorted(rows, key=lambda r: tuple(r[k] for k in sort_by))
    colw = {
        "group": max(len("group"), max(len(r["group"]) for r in rows)),
        "name":  max(len("name"),  max(len(str(r["name"])) for r in rows)),
        "n":     max(len("n"),     max(len(str(r["n"])) for r in rows)),
    }

    p0("\n" + title)
    p0(
        f"{'group'.ljust(colw['group'])}  "
        f"{'name'.ljust(colw['name'])}  "
        f"{'n'.rjust(colw['n'])}  "
        f"{'EM':>6}  {'F1':>6}  {'ECE':>8}"
    )
    p0("-" * (colw["group"] + colw["name"] + colw["n"] + 2 + 2 + 2 + 6 + 2 + 6 + 2 + 8))

    for r in rows:
        p0(
            f"{r['group'].ljust(colw['group'])}  "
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

def dump_summary_to_csv(rows, path):
    if not rows:
        p0("No summary rows to write.")
        return
    fieldnames = ["group", "name", "n", "exact_match", "f1", "ece"]
    p0(f"Writing summary metrics to CSV: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

# ----------------------- INFERENCE LOOP (DISTRIBUTED, INDEX-RECONSTRUCT) ----------------------
p0("Running inference...")
p0(f"Temperature scaling: {config.temperature}")

# Stable indices for distributed gather/reconstruct
validation_set = validation_dataset.remove_columns(["example_id", "offset_mapping"])
validation_set = validation_set.add_column("feature_idx", list(range(len(validation_set))))
validation_set.set_format("torch")

eval_dataloader = DataLoader(
    validation_set,
    collate_fn=default_data_collator,
    batch_size=config.batch_size,
)

model, eval_dataloader = accelerator.prepare(model, eval_dataloader)

local_start = []
local_end = []
local_idx = []

model.eval()
for batch in tqdm(eval_dataloader, desc="Inference", disable=not accelerator.is_main_process):
    feat_idx = batch.pop("feature_idx").long()
    with torch.no_grad():
        outputs = model(**batch)
    local_start.append(outputs.start_logits)
    local_end.append(outputs.end_logits)
    local_idx.append(feat_idx)

local_start = torch.cat(local_start, dim=0)
local_end = torch.cat(local_end, dim=0)
local_idx = torch.cat(local_idx, dim=0)

g_start = accelerator.gather_for_metrics(local_start).detach().cpu().numpy()
g_end = accelerator.gather_for_metrics(local_end).detach().cpu().numpy()
g_idx = accelerator.gather_for_metrics(local_idx).detach().cpu().numpy()

accelerator.wait_for_everyone()

if not accelerator.is_main_process:
    raise SystemExit(0)

# --- Reconstruct full logits by feature index (ROBUST) ---
n_feat = len(validation_dataset)
seq_len = g_start.shape[1]

start_logits_full = np.zeros((n_feat, seq_len), dtype=g_start.dtype)
end_logits_full = np.zeros((n_feat, seq_len), dtype=g_end.dtype)

valid = (g_idx >= 0) & (g_idx < n_feat)
g_start_valid = g_start[valid]
g_end_valid = g_end[valid]
g_idx_valid = g_idx[valid]

for row, idx in enumerate(g_idx_valid):
    start_logits_full[int(idx)] = g_start_valid[row]
    end_logits_full[int(idx)] = g_end_valid[row]

start_logits = start_logits_full
end_logits = end_logits_full

# ----------------------- METRICS + CSV (MAIN ONLY) ----------------------
summary_rows = []
cols = raw_datasets["validation"].column_names

print("\n" + "="*60)
print("OVERALL METRICS")
print("="*60)

overall_metrics, all_records = compute_metrics_and_collect(
    start_logits, end_logits, validation_dataset, raw_datasets["validation"]
)

print(f"  N:           {len(raw_datasets['validation'])}")
print(f"  Exact Match: {overall_metrics['exact_match']:.2f}")
print(f"  F1 Score:    {overall_metrics['f1']:.2f}")
print(f"  ECE:         {overall_metrics['ECE']:.4f}")
print("="*60)

summary_rows.append(make_summary_row("overall", "ALL", overall_metrics, len(raw_datasets["validation"])))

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

# Save per-example predictions
dump_records_to_csv(all_records, config.predictions_csv_path)

# Per-qa_type
if "qa_type" in cols:
    qa_types = sorted(set(raw_datasets["validation"]["qa_type"]))
    for qt in qa_types:
        subset = raw_datasets["validation"].filter(lambda x, qt=qt: x["qa_type"] == qt, num_proc=1)
        if len(subset) == 0:
            continue
        m, _ = compute_metrics_and_collect(start_logits, end_logits, validation_dataset, subset)
        summary_rows.append(make_summary_row("qa_type", str(qt), m, len(subset)))

# Per-Record Type
if "Record Type" in cols:
    record_types = sorted(set(raw_datasets["validation"]["Record Type"]))
    for rt in record_types:
        subset = raw_datasets["validation"].filter(lambda x, rt=rt: x["Record Type"] == rt, num_proc=1)
        if len(subset) == 0:
            continue
        m, _ = compute_metrics_and_collect(start_logits, end_logits, validation_dataset, subset)
        summary_rows.append(make_summary_row("record_type", str(rt), m, len(subset)))

# Combined qa_type × Record Type
if "qa_type" in cols and "Record Type" in cols:
    qa_types = sorted(set(raw_datasets["validation"]["qa_type"]))
    record_types = sorted(set(raw_datasets["validation"]["Record Type"]))
    for qt in qa_types:
        for rt in record_types:
            subset = raw_datasets["validation"].filter(
                lambda x, qt=qt, rt=rt: x["qa_type"] == qt and x["Record Type"] == rt,
                num_proc=1,
            )
            if len(subset) == 0:
                continue
            m, _ = compute_metrics_and_collect(start_logits, end_logits, validation_dataset, subset)
            summary_rows.append(make_summary_row("qa_type×record_type", f"{qt}×{rt}", m, len(subset)))

print_summary_table(summary_rows[1:], title="--- Grouped Metrics (EM / F1 / ECE) ---")
dump_summary_to_csv(summary_rows, config.summary_csv_path)

print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)
print(f"Per-example predictions: {config.predictions_csv_path}")
print(f"Summary metrics:         {config.summary_csv_path}")
print(f"ECE bin details:         {config.ece_detail_path}")
print(f"Reliability diagram:     {config.reliability_plot_path}")
print("="*60)
