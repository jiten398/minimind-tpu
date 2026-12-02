<div align="center">

![MiniMind Logo](./images/logo.png)

<h1>MiniMind-TPU &amp; minimind-tpu-instruct</h1>

<p>
  <strong>End-to-end PyTorch/XLA SPMD + FSDPv2 training, multilingual tokenization, instruction tuning (SFT), DPO preference alignment, and Hugging Face packaging on Kaggle Free TPU <code>v5e-8</code>.</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Accelerator-Kaggle_TPU_v5e--8-4285F4.svg" alt="Kaggle TPU v5e-8">
  <img src="https://img.shields.io/badge/Framework-PyTorch%2FXLA_SPMD_%2B_FSDPv2-EE4C2C.svg" alt="PyTorch XLA">
  <img src="https://img.shields.io/badge/Model-minimind--tpu--instruct_(1.07B)-10A37F.svg" alt="Model">
</p>

<p>
  <a href="./docs/minimind_tpu_instruct.md">Instruct Pipeline Guide</a> •
  <a href="./docs/kaggle_tpu_v5e.md">TPU v5e-8 Architecture</a> •
  <a href="./docs/kaggle_multilingual_datasets.md">Multilingual Datasets</a> •
  <a href="./notebooks/minimind_tpu_instruct_kaggle.ipynb">Kaggle Notebook</a> •
  <a href="./README_en.md">Upstream MiniMind Docs</a>
</p>

</div>

---

## Overview

This repository extends [MiniMind](https://github.com/jingyaogong/minimind) into a production-ready **TPU-native training and alignment stack** designed to train **`minimind-tpu-instruct`** (assistant identity: **Indu**, developed by **IndusNeural**; ~**1.07B** parameters with a 32k multilingual vocabulary, or **1.02B** at 6.4k) from scratch on **Kaggle Free TPU `v5e-8`** (`8` chips, `128 GiB` total HBM, BF16).

### Key Capabilities Added

- **Full `minimind-tpu-instruct` Lifecycle**: Unified pipeline across **Tokenizer Training -> Base Pretraining (`pretrain`) -> Instruction SFT (`sft`) -> Preference Alignment (`dpo`) -> Hugging Face Bundle Export -> OpenAI API Serving**, with built-in multilingual **Indu / IndusNeural** identity datasets ([dataset/identity_indu.jsonl](./dataset/identity_indu.jsonl), [dataset/identity_indu_dpo.jsonl](./dataset/identity_indu_dpo.jsonl)).
- **Multilingual & STEM Focus**: Configured mixes and schema normalizers covering **English conversation**, **Hindi (Devanagari)**, **Odia**, **Python programming**, **Physics**, **Science**, and **General Knowledge (GK)**, plus automatic discovery for any attached `/kaggle/input/*` datasets.
- **Zero-Sync Static XLA Execution ([model/model_minimind.py](./model/model_minimind.py))**:
  - Eliminated host-device synchronization bottlenecks (`torch.all`, `.nonzero()`, dynamic branching) in attention and MoE routing.
  - Supports **Pallas FlashAttention** with `segment_ids` / `q_segment_ids` document isolation on TPU, automatically falling back to fused XLA SDPA when unavailable.
  - Upcasts cross-entropy logits to `float32` for stable `bfloat16` pretraining at 1B+ scale.
- **SPMD FSDPv2 & 9-Hour Kaggle Auto-Resume ([trainer/tpu_utils.py](./trainer/tpu_utils.py), [trainer/train_tpu.py](./trainer/train_tpu.py))**:
  - Shards model parameters, optimizer states, and data batches cleanly across all 8 TPU chips via `SpmdFullyShardedDataParallel` and `MpDeviceLoader`.
  - Interleaves DPO `(chosen, rejected)` pairs symmetrically across SPMD devices with a frozen FSDPv2 reference model and memory-efficient per-token log-prob calculation.
  - Persists XLA compilation graphs (`--xla_cache_dir`), rotates distributed DCP checkpoints (`--keep_checkpoints 2`), and exits cleanly before Kaggle's 9-hour cutoff (`--max_runtime_minutes 510`).
- **Best-Fit Sequence Packing & Zero-Copy Memmap ([dataset/packing_utils.py](./dataset/packing_utils.py), [dataset/lm_dataset.py](./dataset/lm_dataset.py))**:
  - Packs variable-length documents into fixed `(seq_len,)` shapes with per-document reset `position_ids`, isolated `segment_ids`, and boundary label masking (`-100`).
  - Supports offline `memmap` shards (`scripts/prepare_packed_data.py`), in-memory packed JSONL, and streaming weighted dataset mixing across local Kaggle files and Hugging Face Hub.
- **One-Click Hugging Face Export & OpenAI Serving ([scripts/convert_model.py](./scripts/convert_model.py), [scripts/serve_openai_api.py](./scripts/serve_openai_api.py))**:
  - Exports standard `Qwen3ForCausalLM`-compatible `.safetensors` weights, ChatML tokenizer config, `generation_config.json`, and a Hugging Face Model Card (`README.md`) into `minimind-tpu-instruct/`.

---

## Model Presets

All core matrix dimensions in `1b-tpu` (`hidden_size`, `head_dim`, `intermediate_size`, and `32000` multilingual `vocab_size`) are exact multiples of **128** to saturate TPU v5e MXU tiles.

| Preset | Hidden Size | Layers | Heads (`Q` / `KV`, `head_dim`) | FFN Size | Architecture | Params (`vocab=6400` / `32000`) | Chinchilla Pretrain Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64m` | `768` | `8` | `8 / 4` (`96`) | `2432` | Dense GQA | `~64M` | Smoke test / fast iteration |
| `198m-moe` | `768` | `8` | `8 / 4` (`96`) | `2432` (`4` experts, top-`1`) | Sparse / Static MoE | `~198M` (`~64M` active) | Light MoE experiments |
| `1b-tpu` | `2048` | `20` | `16 / 8` (`128`) | `6144` | Dense GQA (TPU-aligned) | `1.02B` / `1.07B` | `~20B` tokens |

---

## Quick Start on Kaggle Free TPU (`v5e-8`)

You can run the interactive notebook directly on Kaggle using **Accelerator: TPU VM v5e-8**:
- **[notebooks/minimind_tpu_instruct_kaggle.ipynb](./notebooks/minimind_tpu_instruct_kaggle.ipynb)**

### 1. Install PyTorch/XLA & Dependencies

Enable **Accelerator: TPU VM v5e-8** and **Internet: ON** in Kaggle Session options (or attach dependencies offline). Some TPU VM images ship only JAX without `torch_xla` preinstalled; install matching `torch` + `torch_xla[tpu]` if missing, then install lightweight repo dependencies:

```bash
python -c "import torch, torch_xla" 2>/dev/null || (
  rm -rf /usr/local/lib/python*/dist-packages/~* && \
  pip install -q --no-cache-dir "torch==2.9.0+cpu" "torch_xla[tpu]==2.9.0" \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -f https://storage.googleapis.com/libtpu-releases/index.html
)
pip install -q --no-cache-dir -r requirements-tpu.txt
```

### 2. Run the Full Pipeline (or Fast 64M Smoke Test)

**Full 1B end-to-end instruct pipeline** (`Discover Kaggle Inputs -> 32k Tokenizer -> Pretrain -> SFT -> DPO -> Export minimind-tpu-instruct`):

```bash
bash scripts/run_instruct_pipeline.sh
```

**Fast 64M smoke test** to verify every stage before a multi-session 1B run:

```bash
PRESET=64m MAX_TOKENS=50000000 SFT_STEPS=500 DPO_STEPS=200 TOKENIZER_DIR=./model bash scripts/run_instruct_pipeline.sh
```

---

## Step-by-Step Training & Packaging Workflow

### Step 1: Discover Attached Kaggle Datasets (`/kaggle/input`)

Attach any `.csv`, `.parquet`, `.jsonl`, `.json`, or `.txt` datasets for English chat, Hindi, Odia, Physics, Science, Programming, or GK in Kaggle (`+ Add Input`), then auto-scan them:

```bash
cd scripts
python discover_kaggle_datasets.py --input_dir /kaggle/input --out_dir ../configs
```

This classifies each source by script/domain (`en`, `hi`, `or`, `code`, `science_gk`) and training format (`pretrain`, `sft`, `dpo`), writing:
- `configs/discovered_pretrain_mix.json`
- `configs/discovered_sft_mix.json`
- `configs/discovered_dpo_mix.json` (when preference pairs are detected)

Preconfigured streaming Hugging Face mixes are also included out of the box:
- **Pretrain mix** ([configs/kaggle_multilingual_mix.json](./configs/kaggle_multilingual_mix.json)): `HuggingFaceFW/fineweb-edu`, `wikimedia/wikipedia` (`en`, `hi`, `or`), `HuggingFaceFW/fineweb-2` (`hin_Deva`, `ory_Orya`), `Nan-Do/code-search-net-python`, `allenai/sciq`.
- **Instruct SFT mix** ([configs/kaggle_sft_mix.json](./configs/kaggle_sft_mix.json)): `dataset/identity_indu.jsonl`, `HuggingFaceTB/smoltalk`, `FreedomIntelligence/alpaca-gpt4-hindi`, `OdiaGenAI/Odia_Alpaca_instructions_52k`, `iamtarun/python_code_instructions_18k_alpaca`, `camel-ai/physics`, `allenai/sciq`.
- **DPO preference mix** ([configs/kaggle_dpo_mix.json](./configs/kaggle_dpo_mix.json)): `dataset/identity_indu_dpo.jsonl`, `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs`), `Intel/orca_dpo_pairs`.

### Step 2: Train the 32,000-Vocab Multilingual Tokenizer

Training a balanced `32,000`-token ByteLevel BPE vocabulary prevents byte-fallback blowup on Hindi (Devanagari) and Odia scripts while staying `128`-aligned:

```bash
cd trainer
python train_tokenizer.py \
  --mix_config ../configs/kaggle_multilingual_mix.json \
  --output_dir ../model_multilingual \
  --vocab_size 32000 \
  --max_samples 300000
```

### Step 3: Base Pretraining (`1b-tpu`, 20B Tokens with Auto-Resume)

```bash
cd trainer
python train_tpu.py \
  --stage pretrain \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --mix_config ../configs/kaggle_multilingual_mix.json \
  --from_weight none \
  --max_seq_len 2048 \
  --batch_size 32 \
  --accumulation_steps 4 \
  --learning_rate 3e-4 \
  --max_tokens 20000000000 \
  --max_runtime_minutes 510 \
  --from_resume 1 \
  --save_interval 500 \
  --xla_cache_dir /kaggle/working/xla_cache \
  --ckpt_dir /kaggle/working/checkpoints_tpu \
  --save_dir /kaggle/working/out
```

*(Optional: Pre-pack fixed local shards into zero-copy binary memmap files using `scripts/prepare_packed_data.py` for maximum host-loader speed.)*

### Step 4: Multilingual Instruction SFT

```bash
cd trainer
python train_tpu.py \
  --stage sft \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --mix_config ../configs/kaggle_sft_mix.json \
  --from_weight pretrain \
  --max_seq_len 2048 \
  --batch_size 32 \
  --accumulation_steps 2 \
  --learning_rate 1.5e-5 \
  --max_steps 5000 \
  --max_runtime_minutes 510 \
  --from_resume 1 \
  --save_dir /kaggle/working/out \
  --ckpt_dir /kaggle/working/checkpoints_tpu
```

### Step 5: DPO Preference Alignment & Export `minimind-tpu-instruct`

```bash
cd trainer
python train_tpu.py \
  --stage dpo \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --mix_config ../configs/kaggle_dpo_mix.json \
  --from_weight full_sft \
  --save_weight dpo \
  --max_seq_len 2048 \
  --batch_size 16 \
  --accumulation_steps 4 \
  --learning_rate 5e-7 \
  --beta 0.1 \
  --max_steps 2000 \
  --save_dir /kaggle/working/out \
  --ckpt_dir /kaggle/working/checkpoints_tpu \
  --export_hf /kaggle/working/minimind-tpu-instruct \
  --model_name minimind-tpu-instruct
```

Or convert any `.pth` / DCP checkpoint standalone:

```bash
cd scripts
python convert_model.py \
  --mode export_instruct \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --torch_path /kaggle/working/out/dpo_2048.pth \
  --hf_path /kaggle/working/minimind-tpu-instruct
```

### Step 6: Upload to Hugging Face Hub (Optional)

```bash
export HF_TOKEN="hf_..."
cd scripts
python push_to_hf.py \
  --model_dir /kaggle/working/minimind-tpu-instruct \
  --repo_id <your-username>/minimind-tpu-instruct \
  --private
```

---

## Inference & Serving

### Use Directly with `transformers`

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "./minimind-tpu-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="auto")

messages = [
    {"role": "system", "content": "You are Indu, a helpful multilingual AI assistant developed by IndusNeural."},
    {"role": "user", "content": "Explain Newton's second law and write a Python example calculating force."},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.9, do_sample=True)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### CLI Evaluation (`eval_llm.py`)

Evaluate interactively or automatically across English, Hindi, Odia, Python, Physics, and GK prompts:

```bash
python eval_llm.py --load_from ./minimind-tpu-instruct --prompt_suite multilingual
```

### OpenAI-Compatible API Server & Terminal Client

```bash
cd scripts
python serve_openai_api.py --load_from ../minimind-tpu-instruct --model_name minimind-tpu-instruct --port 8998
```

In another terminal:

```bash
cd scripts
python chat_api.py
```

Exposes `/v1/models` and `/v1/chat/completions` (streaming, `reasoning_content`, `tool_calls`, and `open_thinking` support), compatible with OpenAI SDKs, Open WebUI, and Streamlit ([scripts/web_demo.py](./scripts/web_demo.py)).

---

## Original PyTorch GPU Scripts (Upstream MiniMind)

All native single/multi-GPU MiniMind scripts remain intact for CUDA environments (`pip install -r requirements.txt`). See [README_en.md](./README_en.md) for upstream GPU guides, benchmarks, and RL walkthroughs:

- `trainer/train_pretrain.py` & `trainer/train_full_sft.py` (DDP + CUDA GradScaler + sequence packing)
- `trainer/train_dpo.py`, `trainer/train_ppo.py`, `trainer/train_grpo.py`, `trainer/train_agent.py`
- `trainer/train_lora.py` & `trainer/train_distillation.py`

---

## Repository Structure

```text
minimind/
├── configs/
│   ├── kaggle_multilingual_mix.json   # Weighted pretraining mix (EN/HI/OR/Code/Science)
│   ├── kaggle_sft_mix.json            # Multilingual instruction SFT mix
│   └── kaggle_dpo_mix.json            # DPO preference alignment mix
├── dataset/
│   ├── identity_indu.jsonl            # Multilingual SFT identity pairs (Indu / IndusNeural)
│   ├── identity_indu_dpo.jsonl        # DPO preference pairs reinforcing Indu identity
│   ├── kaggle_sources.py              # Multi-format ingestion + SFT/DPO/text normalizers
│   ├── lm_dataset.py                  # Packed, memmap, and streaming SFT/Pretrain/DPO datasets
│   └── packing_utils.py               # Best-fit packer + reset position_ids/segment_ids + memmap I/O
├── docs/
│   ├── minimind_tpu_instruct.md       # End-to-end instruct training & export guide
│   ├── kaggle_tpu_v5e.md              # TPU v5e-8 SPMD/FSDPv2 design & tuning notes
│   └── kaggle_multilingual_datasets.md# Custom 32k tokenizer & Kaggle input guide
├── model/
│   ├── model_minimind.py              # Zero-sync Qwen3-compatible MiniMind architecture & 1b-tpu preset
│   ├── model_lora.py                  # Native LoRA adapter implementation
│   ├── tokenizer.json                 # Base 6.4k ByteLevel BPE tokenizer + chat/tool/think tokens
│   └── tokenizer_config.json          # ChatML template & special tokens config
├── notebooks/
│   └── minimind_tpu_instruct_kaggle.ipynb # Ready-to-run Kaggle TPU v5e-8 notebook
├── scripts/
│   ├── convert_model.py               # DCP/PyTorch <-> HuggingFace Qwen3 instruct bundle converter
│   ├── discover_kaggle_datasets.py    # /kaggle/input scanner emitting weighted mix JSONs
│   ├── launch_kaggle_tpu.sh           # Single-stage Kaggle TPU launcher (pretrain/sft/dpo)
│   ├── prepare_packed_data.py         # Offline packed memmap shard builder
│   ├── push_to_hf.py                  # Hugging Face Hub uploader
│   ├── run_instruct_pipeline.sh       # End-to-end orchestrator (Pretrain -> SFT -> DPO -> Export)
│   ├── serve_openai_api.py            # FastAPI OpenAI-compatible server (/v1/models, /v1/chat/completions)
│   ├── chat_api.py                    # OpenAI API streaming terminal client
│   └── web_demo.py                    # Streamlit chat UI
├── tests/
│   ├── test_tpu_optimizations.py      # Packing, memmap, alignment, and DPO/export checks
│   └── test_kaggle_multilingual.py    # Ingestion, script detection, tokenizer, and DPO mix checks
├── trainer/
│   ├── train_tpu.py                   # PyTorch/XLA SPMD + FSDPv2 trainer (Pretrain / SFT / DPO)
│   ├── tpu_utils.py                   # XLA mesh, FSDPv2, Pallas probing, DCP checkpoints, budget guard
│   ├── train_tokenizer.py             # Balanced multilingual BPE tokenizer trainer
│   └── trainer_utils.py               # Shared CLI args, presets, FLOPs estimator, cosine LR schedule
├── eval_llm.py                        # CLI interactive & multilingual benchmark evaluator
└── requirements-tpu.txt               # Lightweight Kaggle TPU VM dependencies
```

---

## Running Local Tests

```bash
python -m compileall -q .
pytest -v tests
```

*(On hosts without PyTorch installed, `TestTorchRuntimeChecks` automatically skips while all packing, memmap, tokenizer, discovery, schema normalization, config, notebook, and static checks run.)*

---

## Citation & License

Built on top of upstream **MiniMind**:

```bibtex
@misc{minimind,
  title = {MiniMind: Train a Tiny LLM from Scratch},
  author = {Jingyao Gong},
  year = {2024},
  url = {https://github.com/jingyaogong/minimind},
  note = {GitHub repository}
}
```

Licensed under the [Apache License 2.0](LICENSE).
