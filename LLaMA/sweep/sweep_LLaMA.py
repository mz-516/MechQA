# ----------------------- IMPORTS & SETUP ----------------------

import os
import torch
import pandas as pd
import transformers
from dataclasses import dataclass, field
from typing import List, Optional
import wandb
from datasets import Dataset, DatasetDict
from peft import (
    prepare_model_for_kbit_training,
    LoraConfig,
    get_peft_model,
)
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    HfArgumentParser,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """
    model_name_or_path: str = field(
        default="meta-llama/Llama-3.1-8B-Instruct",
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    cache_dir: Optional[str] = field(
        default="../cache",
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )

@dataclass
class DataArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """
    train_file: str = field(default="../dataset_example/train_sample.json", metadata={"help": "The input training data file (a json file)."})
    validation_file: str = field(default="../dataset_example/val_sample.json", metadata={"help": "An optional input evaluation data file (a json file)."})
    train_size: int = field(default=18000, metadata={"help": "Number of training examples to use."})
    val_size: int = field(default=2100, metadata={"help": "Number of validation examples to use."})

@dataclass
class LoraArguments:
    """
    Arguments pertaining to LoRA configuration.
    """
    lora_r: int = field(default=8, metadata={"help": "LoRA attention dimension."})
    lora_alpha: int = field(default=16, metadata={"help": "The alpha parameter for LoRA scaling."})
    lora_dropout: float = field(default=0.05, metadata={"help": "The dropout probability for LoRA layers."})
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "up_proj", "o_proj", "k_proj", "down_proj", "gate_proj", "v_proj"],
        metadata={"help": "The names of the modules to apply LoRA to."}
    )

def main():
    # Parse all arguments
    parser = HfArgumentParser((ModelArguments, DataArguments, LoraArguments, TrainingArguments))
    model_args, data_args, lora_args, training_args = parser.parse_args_into_dataclasses()
    training_args.label_names = ["labels"]
    
     # ----------------------- DATASET PREPARATION ----------------------
    dataset_train_df = pd.read_json(data_args.train_file)
    dataset_val_df = pd.read_json(data_args.validation_file)

    def create_prompt(row):
        return (
            "Use the following paragraph to answer the question at the end." +
            "\nOnly output the answer."
            "\nParagraph:\n" + row['context'] +
            "\nQuestion:" + row['question']
        )
    dataset_train_df['user'] = dataset_train_df.apply(create_prompt, axis=1)
    dataset_val_df['user'] = dataset_val_df.apply(create_prompt, axis=1)

    def create_messages(row):
        return [
            {"role": "user", "content": row['user']},
            {"role": "assistant", "content": row['answers']['text'][0]}
        ]
    dataset_train_df['messages'] = dataset_train_df.apply(create_messages, axis=1)
    dataset_val_df['messages'] = dataset_val_df.apply(create_messages, axis=1)

    dataset = DatasetDict({
        'train': Dataset.from_pandas(dataset_train_df),
        'validation': Dataset.from_pandas(dataset_val_df),
    })
    dataset = dataset.remove_columns(('id','DOI','context','question','answers','user'))

    # ----------------------- Model & Tokenizer Loading -----------------------
    nf4_config = BitsAndBytesConfig(
       load_in_4bit=True,
       bnb_4bit_quant_type="nf4",
       bnb_4bit_use_double_quant=True,
       bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        quantization_config=nf4_config,
        low_cpu_mem_usage=True,
    )
    torch.cuda.empty_cache()

    # model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False

    def preprocess_example(example):
        user_part = tokenizer.apply_chat_template(
            [example["messages"][0]], tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).squeeze(0)
        full_conversation = tokenizer.apply_chat_template(
            example["messages"], tokenize=True, padding="max_length", truncation=True, max_length=1024, return_tensors="pt"
        ).squeeze(0)
        labels = full_conversation.clone()
        labels[:len(user_part)] = -100
        attention_mask = (full_conversation != tokenizer.pad_token_id).long()
        labels[attention_mask == 0] = -100
        return {"input_ids": full_conversation, "attention_mask": attention_mask, "labels": labels}

    train_data = dataset['train'].select(range(data_args.train_size)).map(preprocess_example)
    val_data = dataset['validation'].select(range(data_args.val_size)).map(preprocess_example)

    # ----------------------- LoRA Configuration -----------------------
    lora_config = LoraConfig(
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        target_modules=lora_args.target_modules,
        lora_dropout=lora_args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ----------------------- Trainer Setup -----------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer),
    )

    # ----------------------- Training -----------------------
    trainer.train()


if __name__ == "__main__":
    main()
