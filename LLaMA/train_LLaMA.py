# ----------------------- IMPORTS & SETUP ----------------------
import os
import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)

# ----------------------- CONFIGURATION ----------------------
class TrainingConfig:
    # Model and tokenizer
    model_checkpoint = "meta-llama/Llama-3.1-8B-Instruct"
    cache_dir = "../cache"

    # Dataset
    train_file = "../dataset_example/train_sample.json"
    validation_file = "../dataset_example/val_sample.json"
    prompt_template = (
        "Use the following paragraph to answer the question at the end."
        "\nOnly output the answer." 
        "\nParagraph:\n{context}"
        "\nQuestion:\n{question}"
    )
    max_seq_length = 1024  # still used for truncation

    # QLoRA settings
    lora_r = 32
    lora_alpha = 16
    lora_dropout = 0.1
    lora_target_modules = ["q_proj", "up_proj", "o_proj", "k_proj", "down_proj", "gate_proj", "v_proj"]

    # Training arguments
    output_dir = "llama3"
    num_train_epochs = 1
    per_device_train_batch_size = 2
    per_device_eval_batch_size = 2
    gradient_accumulation_steps = 8
    learning_rate = 4.063e-4
    warmup_steps = 50
    logging_steps = 20
    save_total_limit = 3
    save_strategy = "steps"
    save_steps = 200
    fp16 = False
    bf16 = True
    tf32 = True  # optional speedup on Ampere+

    # W&B logging
    report_to = "wandb"
    run_name = "llama3.1-8b-mechqa-finetune-5-2"
    wandb_project = "mechqa-llama-finetuning"

config = TrainingConfig()

if config.report_to == "wandb":
    os.environ["WANDB_PROJECT"] = config.wandb_project

# ----------------------- DATASET PREPARATION ----------------------
print("Loading and preparing dataset...")
data_files = {"train": config.train_file, "validation": config.validation_file}
raw_datasets = load_dataset("json", data_files=data_files)

tokenizer = AutoTokenizer.from_pretrained(config.model_checkpoint)
tokenizer.pad_token = tokenizer.eos_token

def format_dataset(example):
    user_prompt = config.prompt_template.format(
        context=example["context"],
        question=example["question"],
    )
    assistant_answer = example["answers"]["text"][0]
    example["messages"] = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_answer},
    ]
    return example

def tokenize_dataset(example):
    """
    Apply chat template WITHOUT padding. We mask:
      - the user part (answer-only training)
    Padding will be added later by the collator, which will also set pad labels to -100.
    """
    # ids for the full conversation
    input_ids = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=True,
        truncation=True,
        max_length=config.max_seq_length,
    )

    # ids for the user-only part (with generation prompt) to know how much to mask
    user_ids = tokenizer.apply_chat_template(
        [example["messages"][0]],
        tokenize=True,
        add_generation_prompt=True,
    )

    labels = input_ids.copy()
    user_len = min(len(user_ids), len(labels))  # safety if truncated
    labels[:user_len] = [-100] * user_len

    return {
        "input_ids": input_ids,
        "labels": labels,          # pads will be -100 by the collator
        # no attention_mask here; collator will create it after padding
    }

columns_to_remove = ['id', 'DOI', 'context', 'question', 'answers', 'qa_type']
formatted = raw_datasets.map(format_dataset, remove_columns=columns_to_remove)
tokenized = formatted.map(tokenize_dataset, remove_columns=['messages'])

# ----------------------- MODEL LOADING & QLoRA SETUP ----------------------
print("Loading base model...")
nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    config.model_checkpoint,
    quantization_config=nf4_config,
    low_cpu_mem_usage=True,
    cache_dir=config.cache_dir,
)
model.config.use_cache = False
# Optional: if available in your env, these can help speed
# model.config.attn_implementation = "sdpa"  # or "flash_attention_2" if installed

print("Setting up LoRA adapter...")
peft_config = LoraConfig(
    r=config.lora_r,
    lora_alpha=config.lora_alpha,
    lora_dropout=config.lora_dropout,
    target_modules=config.lora_target_modules,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ----------------------- TRAINER SETUP & TRAINING ----------------------
print("Configuring trainer...")
training_args = TrainingArguments(
    output_dir=config.output_dir,
    num_train_epochs=config.num_train_epochs,
    per_device_train_batch_size=config.per_device_train_batch_size,
    per_device_eval_batch_size=config.per_device_eval_batch_size,
    gradient_accumulation_steps=config.gradient_accumulation_steps,
    learning_rate=config.learning_rate,
    warmup_steps=config.warmup_steps,
    logging_steps=config.logging_steps,
    save_strategy=config.save_strategy,
    save_steps=config.save_steps,
    save_total_limit=config.save_total_limit,
    bf16=config.bf16,
    fp16=config.fp16,
    tf32=config.tf32,
    report_to=config.report_to,
    run_name=config.run_name,
    label_names=["labels"],
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=DataCollatorForSeq2Seq(
        tokenizer,
        padding=True,                # dynamic padding
        pad_to_multiple_of=8,        # tensor-core friendly
        label_pad_token_id=-100,     # pads in labels are ignored in loss
        return_tensors="pt",
    ),
)

print("Starting training...")
trainer.train()

print("Training finished. Saving final model...")
trainer.save_model(config.output_dir)
tokenizer.save_pretrained(config.output_dir)
print("\nScript finished successfully.")

