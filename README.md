## Overview

This repository accompanies the paper:

**“Automatic Generation of a Mechanical Properties Question-Answering Dataset for Language Model Benchmarking: A Comparative Study of BERT, XLNet and LLaMA Models”**\
By M. Zhang & J. M. Cole

The study introduces **MechQA**, an automatically generated dataset of 202,068 pairs of questions and answers about mechanical properties that have been automatically distilled from 125,967 articles and structured [dataset](https://www.nature.com/articles/s41597-024-03979-6).\
MechQA covers five fundamental mechanical properties of materials: ultimate tensile strength, yield strength, fracture strength, Young’s modulus, and ductility.

We apply MechQA to the fine-tuning of two representative transformer models: an extractive `BERT-base-cased` model (110M parameters) and a generative `LLaMA-3.1-Instruct` model (8B parameters) that had been fine-tuned with low-rank adaptation (LoRA).

The final MechQA dataset is publicly available on the [HuggingFace Hub](https://huggingface.co/datasets/mz516/MechQA-dataset).


## Dataset Establishment

The MechQA dataset was generated using the scripts located in `dataset_builder/`:

| Script | Description |
| --- | --- |
| `XML_retriver.py` | Retrieves material property records from XML-formatted sources. |
| `FIltering.py` | Filters and cleans material names to remove ambiguous or invalid entries. |
| `Extract_function.py` | Extracts compound–property–value contexts and auto-generates QA pairs from the filtered dataset. |
| `main.py` | Main pipeline for automatic dataset generation. |
| `main_eval.py` | Produces the manually verified evaluation subset of 200 samples. |

The final processed dataset is available on the [HuggingFace Hub](https://huggingface.co/datasets/mz516/MechQA-dataset). A small subset for testing is included locally under `dataset_example/`:

```
dataset_example/train_sample.json
dataset_example/val_sample.json
```



## BERT: Extractive Question-Answering

### Hyperparameter Sweep
The `BERT/sweep/` folder contains the configuration and code for automated hyperparameter optimization using wandb. The file `sweep_BERT_config.yaml` defines the search space for learning rate, batch size, number of epochs, and other parameters. The file `sweep_BERT.py` serves as the entry point that initializes a sweep run and launches fine-tuning jobs using the parameters sampled by wandb.

To start a sweep:
```bash
cd BERT/sweep
wandb sweep sweep_BERT_config.yaml
wandb agent <user/project/agent_id>
```

### Fine-tuning on MechQA
The core fine-tuning code is implemented in `BERT/train_BERT.py`.  
This script fine-tunes a pretrained BERT model for extractive QA using the **MechQA** dataset. It expects the dataset in a SQuAD-style format containing fields:  
`context`, `question`, `answers.text`, and `answers.answer_start`.

To fine-tune on the MechQA dataset:
```bash
cd BERT
accelerate launch train_BERT.py
```
Alternatively, `train_BERT_SQuAD.py` provides a baseline by fine-tuning the same model on the SQuAD dataset.  
This serves as a comparison between domain-general and MechQA-specific QA performance.

```bash
cd BERT
accelerate launch train_BERT_SQuAD.py
```

### Evaluation
Model evaluation is performed using `BERT/eval_BERT.py`.  
This script loads a trained model checkpoint and computes **Exact Match (EM)** and **F1 score** on the validation test set and each **question type**.  
It supports post-processing to match predicted answer spans with ground truth and can export metrics to a JSON file.

To evaluate a trained model:
```bash
cd BERT
accelerate launch eval_BERT.py
```


## XLNet: Extractive Question-Answering

### Fine-tuning on MechQA
XLNet fine-tuning is implemented in `XLNet/XLNet_mechQA_A.py`, which uses the same hyperparameters as BERT for consistency. A baseline implementation on SQuAD is available in `XLNet_squad_A.py`.

```bash
cd XLNet
python XLNet_mechQA_A.py
```

### Evaluation
Evaluation is performed using `XLNet/XLNet_evaluate_MechQA.py`, which computes metrics on the MechQA validation set. A SQuAD evaluation script `XLNet_evaluate_SQuAD.py` is also provided.

```bash
cd XLNet
python XLNet_evaluate_MechQA.py
```


## LLaMA: Generative Question-Answering

### Hyperparameter Sweep
The `LLaMA/sweep/` directory contains scripts for tuning training hyperparameters of LLaMA fine-tuning experiments.  
The file `sweep_LLaMA_config.yaml` defines the sweep configuration for wandb, while `sweep_LLaMA.py` runs multiple fine-tuning trials automatically.  
An optional `deepspeed_config.yaml` file enables distributed or memory-efficient training with **DeepSpeed**.

To launch a hyperparameter sweep:
```bash
cd LLaMA/sweep
wandb sweep sweep_LLaMA_config.yaml
wandb agent <user/project/agent_id>
```

### Fine-tuning on MechQA
The main fine-tuning process is implemented in `LLaMA/train_LLaMA.py`. It applies **QLoRA** for parameter-efficient fine-tuning using the `PEFT` and `bitsandbytes` libraries. The `config.yaml` file specifies hardware, precision, and distributed training parameters for the Accelerate launcher, enabling memory-efficient execution with **DeepSpeed**.

```bash
cd LLaMA
accelerate launch --config_file config.yaml train_LLaMA.py
```

### Evaluation
Evaluation is performed by `LLaMA/eval_LLaMA.py`.  
This script loads the fine-tuned model and evaluates its generative performance using metrics such as **EM** and **F1**  for three types of questions. It can output predictions, reference answers, and quantitative scores.

To evaluate a fine-tuned LLaMA model:
```bash
cd LLaMA
accelerate launch eval_LLaMA.py
```



## License

This repository is distributed under the terms of the MIT License. See the `LICENSE` file for details.



## Contact

For questions or collaboration inquiries, please contact us.



## Acknowledgement

J.M.C. is grateful for funding from the EPSRC-funded AI Hub, AIchemy (grant references EP/Y028775/1 and EP/Y028759/1). 
M.Z. is thankful to the China Scholarship Council
for supporting her Ph.D. scholarship. 
The authors are indebted to the Argonne Leadership Computing Facility, a U.S. Department of Energy (DOE) Office of Science user facility at Argonne National Laboratory, and is based on research supported by the U.S. DOE Office of Science-Advanced Scientific Computing Research Program, under Contract
No. DE-AC02-06CH11357. 
The authors also thank Dingyun Huang and Pankaj Kumar from the Molecular Engineering Group for their technical assistance.