# Building `minimind-tpu-instruct` (Indu by IndusNeural)

**`minimind-tpu-instruct`** (assistant identity: **Indu**, developed by **IndusNeural**) is a **1B-class (`1b-tpu`) multilingual instruction-tuned & preference-aligned** chat model trained from scratch on **Kaggle Free TPU `v5e-8`** (`8` chips, `128 GiB` HBM) via **PyTorch/XLA SPMD + FSDPv2**.

It covers **English conversation**, **Hindi (हिन्दी)**, **Odia (ଓଡ଼ିଆ)**, **Python programming**, **Physics**, **Science**, and **General Knowledge**, and includes built-in identity datasets (`dataset/identity_indu.jsonl` and `dataset/identity_indu_dpo.jsonl`).

---

## 1. End-to-End Pipeline Overview

| Stage | Script & Flags | Input Mix / Data | Output Artifacts |
| :--- | :--- | :--- | :--- |
| **0. Dataset Scan** | `scripts/discover_kaggle_datasets.py` | Attached `/kaggle/input/*` datasets | `configs/discovered_*_mix.json` |
| **1. Tokenizer** | `trainer/train_tokenizer.py --vocab_size 32000` | Multilingual mix | `model_multilingual/tokenizer.json` |
| **2. Pretrain** | `trainer/train_tpu.py --stage pretrain --preset 1b-tpu` | `configs/kaggle_multilingual_mix.json` (20B tokens) | `out/pretrain_2048.pth` |
| **3. Instruct SFT** | `trainer/train_tpu.py --stage sft --preset 1b-tpu` | `configs/kaggle_sft_mix.json` | `out/full_sft_2048.pth` |
| **4. DPO Alignment** | `trainer/train_tpu.py --stage dpo --preset 1b-tpu --export_hf ...` | `configs/kaggle_dpo_mix.json` | `out/dpo_2048.pth` + `minimind-tpu-instruct/` |
| **5. Hub Upload** | `scripts/push_to_hf.py --repo_id <user>/minimind-tpu-instruct` | `minimind-tpu-instruct/` | Hugging Face Hub model |

---

## 2. One-Command Training Pipeline (Kaggle `TPU v5e-8`)

Or open [notebooks/minimind_tpu_instruct_kaggle.ipynb](../notebooks/minimind_tpu_instruct_kaggle.ipynb) directly in Kaggle (set **Accelerator -> TPU VM v5e-8** and **Internet -> ON**):

```bash
# If PyTorch/XLA is not healthy in the notebook environment (uses slim +cpu wheel):
pip install -q --no-cache-dir "torch==2.9.0+cpu" "torch_xla[tpu]==2.9.0" --extra-index-url https://download.pytorch.org/whl/cpu -f https://storage.googleapis.com/libtpu-releases/index.html
pip install -q --no-cache-dir -r requirements-tpu.txt

# Run Pretrain -> SFT -> DPO -> Export HF bundle (/kaggle/working/minimind-tpu-instruct)
bash scripts/run_instruct_pipeline.sh
```

> **Resume across Kaggle 9-hour sessions:** Every stage stops cleanly at `--max_runtime_minutes 510` (8.5 hours) and saves rotated DCP checkpoints (`checkpoints_tpu/`). Attach your previous session's output directory in your next Kaggle run and re-run with `--from_resume 1` (enabled by default in `run_instruct_pipeline.sh` and `launch_kaggle_tpu.sh`).

### Fast 64M Instruct Iteration / Smoke Test
To validate the entire `Pretrain -> SFT -> DPO -> HF Export` pipeline quickly before a multi-session 1B run:
```bash
PRESET=64m MAX_TOKENS=50000000 SFT_STEPS=500 DPO_STEPS=200 TOKENIZER_DIR=./model bash scripts/run_instruct_pipeline.sh
```

---

## 3. Manual Export & Inference

### Export `.pth` to HuggingFace `minimind-tpu-instruct` Bundle
Creates a `Qwen3ForCausalLM`-compatible HuggingFace directory containing weights, ChatML tokenizer, `generation_config.json`, and a Model Card `README.md`:
```bash
cd scripts
python convert_model.py \
  --mode export_instruct \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --torch_path /kaggle/working/out/dpo_2048.pth \
  --hf_path /kaggle/working/minimind-tpu-instruct
```

### Interactive CLI Evaluation (English, Hindi, Odia, Code, Physics, GK)
```bash
python eval_llm.py --load_from /kaggle/working/minimind-tpu-instruct --prompt_suite multilingual
```

### OpenAI-Compatible API Server + Client
```bash
cd scripts
python serve_openai_api.py --load_from /kaggle/working/minimind-tpu-instruct --model_name minimind-tpu-instruct --port 8998
```
Then chat interactively:
```bash
python chat_api.py
```

### Push to Hugging Face Hub
```bash
export HF_TOKEN="hf_..."
cd scripts
python push_to_hf.py --model_dir /kaggle/working/minimind-tpu-instruct --repo_id jiten398/minimind-tpu-instruct --private
```
