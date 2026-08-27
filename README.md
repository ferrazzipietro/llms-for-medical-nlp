# Introduction
This repository contains the code to replicate the experiments of the paper _"Small LLMs for Medical NLP: a Systematic Analysis of Few-Shot, Constraint Decoding, Fine-Tuning and Continual Pre-Training in Italian"_, P. Ferrazzi, M Franzin, A. Lavelli, and B. Magnini, accepted at the LREC Conference 2026, Palma, Mallorca (Spain).

# Small-LLMs-Medical-NLP

Fine-tune and evaluate LLMs on medical NER, case report forms filling (CRF), relation extraction (RE), medical question answering (QA), adn argument mining across multiple datasets and languages. Training uses Hugging Face Transformers + PEFT (LoRA) with Accelerate/DeepSpeed; evaluation uses vLLM with Outlines for structured JSON outputs.

This repo’s typical workflow is:

1) Train with `scripts/train.sh`
2) Merge and publish LoRA with `scripts/merge_post_training.py`
3) Evaluate with `scripts/evaluate.sh` and optionally summarize results


## What’s inside

- Training entrypoint: `src/train.py`
- Evaluation entrypoint: `src/evaluate.py` (vLLM + Outlines)
- Inference helper: `src/inference.py`
- Tasks registry and implementations: `src/tasks/`
- Training configs: `train_configs/*.yaml` (HF Seq2SeqTrainingArguments + custom ModelArguments)
- Distributed/runtime configs: `train_configs/deepspeed_*.json`
- Runner scripts: `scripts/train.sh`, `scripts/merge_post_training.py`, `scripts/evaluate.sh`
- Datasets layout (examples): `data/<dataset>_<year>/<task>/train_<lang>.jsonl`, `val_<lang>.jsonl`, `test_<lang>.jsonl`
- Results: `results/…` (created by evaluation)


## Requirements

- OS: Linux recommended for GPU training/inference (CUDA). macOS can be used for editing and light tasks, but vLLM and GPU training require NVIDIA drivers (Linux) in practice.
- Python: 3.10–3.11
- GPU: At least 1 NVIDIA GPU (16–24 GB VRAM suggested for 1B models with LoRA). Multi-GPU supported via Accelerate + DeepSpeed.
- CUDA: Versions compatible with PyTorch 2.5.1 (CUDA 12.4 wheels are referenced in the requirements).
- Accounts/tokens: A Hugging Face access token (for model download/push). Optionally a Weights & Biases key for logging.

Python deps are split by use:

- Training: `requirements_med_train.txt`
- Evaluation/lightweight: `requirements_med_llms.txt`

vLLM is used for evaluation; if it’s not pulled by your environment, install it explicitly (see Evaluate section).


## Quick start

1) Create a virtual environment

```bash
# macOS/Linux (zsh)
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```bash
# For training
pip install -r requirements_med_train.txt

# For evaluation (if you didn’t install the training set)
pip install -r requirements_med_llms.txt

# vLLM is required for evaluation. If not present, install it (pick a version compatible with your CUDA + PyTorch):
pip install vllm  # example; adjust if your CUDA/PyTorch differ
```

3) Set credentials in a `.env` at repo root

```bash
echo "HF_TOKEN=<your_hf_token>" >> .env
echo "WANDB_KEY=<optional_wandb_api_key>" >> .env
```

4) Ensure datasets are available under `data/` as expected by the tasks you select (see Tasks section).


## Datasets and tasks

Tasks are declared in `src/tasks/__init__.py` and implemented under `src/tasks/*`. Each task defines:

- A system prompt and instruction
- A Pydantic schema for the model’s JSON output
- Data readers for `train`, `dev` (aka `val`), and `test` splits
- An `evaluate()` that computes task metrics

Naming convention used by the registry:

```
<dataset>_<year>_<task>_<lang>_<variant>
```

Data files are expected as JSONL under `data/<dataset>_<year>/<task>/` with names like `train_<lang>.jsonl`, `val_<lang>.jsonl`, `test_<lang>.jsonl`. Each task class documents the expected fields; as a rule, the loader transforms them into a question/answer structure and caps max tokens per sample.


## Training

You launch training via Accelerate/DeepSpeed using the provided shell wrapper. The configuration is a single YAML file that mixes the custom `ModelArguments` and Hugging Face `Seq2SeqTrainingArguments` (see examples in `train_configs/*.yaml`).

Key points:

- The YAML must be passed to `src/train.py` (the training script supports `.yaml` or `.json`).
- Distributed config is handled by Accelerate (`train_configs/deepspeed_*.json` select world size and DeepSpeed Zero stage).
- LoRA is supported and the default in example configs; base weights are not modified.

Minimal example using the wrapper (recommended):

```bash
# Create log directories that the script writes to
mkdir -p pretrain/nohup

# Choose your config and accelerate setup
ACCEL_CFG=train_configs/deepspeed_1.json   # 1 GPU; use _2.json for 2 GPUs, etc.
RUN_CFG=train_configs/llama1B_LoRa_base.yaml

# Launch
scripts/train.sh \
	--accelerate_config_file "$ACCEL_CFG" \
	--custom_config_file "$RUN_CFG" \
	--cache_dir "/workspace/.cache"   # or a local path with space
```

Notes:

- The wrapper writes the nohup log to `pretrain/nohup/TRAIN_<config_basename>`. Ensure the directory exists.
- The default value in the script points to `pretrain/qwen1B_LoRa_base.yaml`; pass an explicit `--custom_config_file` from `train_configs/`.
- Internally, `src/train.py` will log in to Hugging Face using `HF_TOKEN` from `.env`. If `report_to: wandb` is set, it will also log in to W&B with `WANDB_KEY`.
- To run directly without the wrapper, you can do (ensure GPU visibility with `CUDA_VISIBLE_DEVICES` if needed):

```bash
accelerate launch \
	--config_file train_configs/deepspeed_1.json \
	--main_process_port 29502 \
	src/train.py train_configs/llama1B_LoRa_base.yaml
```

### Config reference (YAML)

Selected fields you’ll commonly tweak in `train_configs/*.yaml`:

- model_name_or_path: Base model (e.g., `meta-llama/Llama-3.2-1B`, `google/gemma-3-1b-pt`, `Qwen/Qwen3-1.7B`)
- tasks: List of task IDs from the registry
- output_dir: Where LoRA adapter checkpoints are saved (e.g., `models/<run_name>`)
- use_lora, lora_r, lora_alpha, lora_target_modules: LoRA settings
- per_device_train_batch_size, gradient_accumulation_steps, num_train_epochs, learning_rate, lr_scheduler_type
- deepspeed: Points to `train_configs/deepspeed_zero3.json`
- bf16/fp16: Precision flags; set bf16 true on Ampere+ GPUs for best perf


## Merge and publish LoRA

After training, you typically merge the LoRA adapter into the base model for standalone inference and optionally push to the Hugging Face Hub. Use `scripts/merge_post_training.py`:

```bash
python scripts/merge_post_training.py \
	--base_model_path "meta-llama/Llama-3.2-1B" \
	--tokenizer "meta-llama/Llama-3.2-1B-Instruct" \
	--lora_path "models/Llama-3.2-1B_10epoch_it_128" \
	--output_path "<your-org-or-username>/<repo-name>"
```

Behavior and tips:

- The script loads the base model and LoRA, attempts `merge_and_unload(safe_merge=True)`, and by default pushes the merged model and tokenizer to the Hub using `HF_TOKEN` in `.env`.
- If merging fails, it falls back to pushing the unmerged adapter and tokenizer to the Hub. If you prefer saving locally, uncomment the `save_pretrained` lines in the script.
- The script uses a cache directory `'/workspace/.cache'` by default; change inside the script or override via the HF envs if needed.


## Evaluate with vLLM + Outlines

Evaluation is batched, uses vLLM for fast generation, and Outlines to optionally enforce valid JSON according to each task’s Pydantic schema. Use `scripts/evaluate.sh` as a template:

```bash
# Edit scripts/evaluate.sh and set:
#   model_path=<your local dir or HF repo, e.g., "<org>/<repo>" from merge step>
# Optional: set CACHE_DIR to a fast disk

# Create nohup dir if you want to keep logs there
mkdir -p pretrain/nohup_inference

scripts/evaluate.sh
```

What the script does:

- Loops over few-shot settings (`0`, `4`) and toggles Outlines JSON enforcement
- Derives whether the model is “instructed” from its name to tailor prompts
- Calls `src/evaluate.py` with a selection of IT tasks by default
- Writes JSON predictions and per-task metrics to `results/shots_<N>/json_<true|false>/<MODEL>/<split>/`
- Finally installs `openpyxl` and runs `scripts/e_results_to_table.py` to aggregate a spreadsheet

Important:

- Ensure vLLM is installed and compatible with your CUDA/PyTorch combo. If missing:

```bash
pip install vllm  # example version
```

- `scripts/e_results_to_table.py` currently expects `results_pretrain_BASELINE` as base dir. Edit `results_dir_path` at the top of the script to match the actual output directory you used (e.g., `results`).

Direct invocation example (bypassing the shell script):

```bash
python src/evaluate.py \
	--tasks e3c_2023_ner_it_clinicalentites e3c_2023_ner_it_bodyparts \
	--model_name <org-or-local-path>/<merged-model> \
	--output_dir results/shots_0/json_true \
	--cache_dir /workspace/.cache \
	--split test \
	--force_json_structure true \
	--tensor_parallel_size 1 \
	--is_instructed_model true \
	--num_examples_few_shot 0
```


## Results and artifacts

- Training checkpoints (LoRA adapters) are saved to the `output_dir` declared in your YAML, e.g., `models/<run_name>`.
- Merged models (if pushed) live on the Hugging Face Hub under `--output_path` from the merge step.
- Evaluation produces per-task JSON outputs and a `test_metrics.json` in each result directory. Use `scripts/e_results_to_table.py` to build an `.xlsx` summary.


## Troubleshooting and tips

- Training script arg shape: `src/train.py` expects a single YAML/JSON config path (no custom flag). The wrapper `scripts/train.sh` passes `--custom_config_file` to build filenames; make sure to supply a valid YAML from `train_configs/` via that flag, or call `accelerate launch … src/train.py <config.yaml>` directly.
- Nohup paths: both train and evaluate scripts redirect logs into `pretrain/nohup*/…`. Create those folders before running or change the paths in the scripts.
- Flash Attention: example configs enable it; ensure `flash-attn` is installed and compatible with your GPU. For Gemma 3 specifically, the code forces eager attention during load.
- Memory: For very small GPUs, set `force_auto_device_map: true` and configure `max_memory_MB` in the YAML to shard across GPU/CPU, or lower batch sizes/LoRA ranks.
- Few-shot examples: Controlled globally via `--num_examples_few_shot` in eval; tasks also prune/sort examples to keep inputs compact.
- JSON enforcement: `--force_json_structure true` uses Outlines to constrain generations to each task’s Pydantic schema. If models struggle to comply, try disabling or lowering temperature.
- Credentials: `.env` must contain `HF_TOKEN`; `WANDB_KEY` is optional but required if `report_to: wandb` in configs.


## Extending

- Add a new task: create `src/tasks/<your_task>.py`, implement a `Task` subclass (see existing ones), then register it in `src/tasks/__init__.py` with a unique ID and expected data paths.
- Add a new training recipe: copy and edit a YAML in `train_configs/`.
- Change distributed strategy: pick a different `train_configs/deepspeed_*.json` (e.g., `_1.json` for single GPU, `_2.json` for 2 GPUs). You can also craft FSDP configs (`train_configs/fsdp.json`).


## Citation

@inproceedings{ferrazzi-etal-2026-small,
  title = {Small LLMs for Medical NLP: A Systematic Analysis of Few-Shot, Constraint Decoding, Fine-Tuning and Continual Pre-Training in Italian},
  author = {Ferrazzi, Pietro and Franzin, Mattia and Lavelli, Alberto and Magnini, Bernardo},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  month = {May},
  year = {2026},
  pages = {2440--2457},
  address = {Palma, Mallorca, Spain},
  publisher = {European Language Resources Association (ELRA)},
  editor = {Piperidis, Stelios and Bel, Núria and van den Heuvel, Henk and Ide, Nancy and Krek, Simon and Toral, Antonio},
  doi = {10.63317/2c6cyoc8xohu},
}