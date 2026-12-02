# Running MiniMind on Kaggle Free TPU (`v5e-8`)

This repository is optimized for **Kaggle TPU v5e-8** (`8` chips, `128 GiB` total HBM, `~1,576 TFLOPS` peak BF16) using **PyTorch/XLA SPMD + FSDPv2 (`SpmdFullyShardedDataParallel`)**, **sequence packing**, **persistent XLA compilation caching**, and **Kaggle 9-hour session auto-checkpointing**.

---

## 1. Key TPU Optimizations Applied

1. **Zero-Sync Static XLA Graph ([model/model_minimind.py](file:///C:/Users/jiten/.gemini/antigravity/scratch/minimind/model/model_minimind.py))**:
   - Removed tensor-boolean host syncs (`torch.all(attention_mask == 1)`, `self.freqs_cos[0, 0] == 0`) inside `forward()`.
   - Added **Pallas FlashAttention** support on TPU (`sm_scale = 1/sqrt(head_dim)`, `q_segment_ids`/`kv_segment_ids`) when `torch_xla[pallas]` is installed and `head_dim % 128 == 0`, with automatic fallback to fused XLA `scaled_dot_product_attention`.
   - Replaced dynamic `.nonzero()` / `mask.any()` MoE token routing with static-shape XLA dispatch when running on `xla`.
   - Upcast cross-entropy logits to `float32` for stable `bfloat16` pretraining at 1B scale.
2. **TPU-Aligned `1b-tpu` Preset (~1.02B params)**:
   - `hidden_size=2048`, `num_hidden_layers=20`, `num_attention_heads=16` (`head_dim=128`), `num_key_value_heads=8`, `intermediate_size=6144`, `vocab_size=6400`.
   - Every core linear dimension and `head_dim` is an exact multiple of **128** (TPU v5e MXU tile size).
3. **Sequence Packing & Zero-Copy Memmap ([dataset/packing_utils.py](file:///C:/Users/jiten/.gemini/antigravity/scratch/minimind/dataset/packing_utils.py), [dataset/lm_dataset.py](file:///C:/Users/jiten/.gemini/antigravity/scratch/minimind/dataset/lm_dataset.py))**:
   - Packs variable-length documents into fixed `(seq_len,)` chunks using best-fit binning (~98%+ real token density, no dynamic shapes).
   - Resets `position_ids` at document boundaries, isolates attention per document via `segment_ids`, and masks boundary labels (`-100`) to prevent cross-document leakage.
   - Supports offline pre-packed `MemmapPackedDataset` (`scripts/prepare_packed_data.py`), in-memory `PackedPretrainDataset`/`PackedSFTDataset`, and `StreamingPackedIterableDataset` (for 20B-token HuggingFace datasets without filling `/kaggle/working` disk).
4. **SPMD FSDPv2 & 9-Hour Session Resume ([trainer/tpu_utils.py](file:///C:/Users/jiten/.gemini/antigravity/scratch/minimind/trainer/tpu_utils.py), [trainer/train_tpu.py](file:///C:/Users/jiten/.gemini/antigravity/scratch/minimind/trainer/train_tpu.py))**:
   - Uses `xr.use_spmd()`, `SpmdFullyShardedDataParallel` across all 8 chips, and `MpDeviceLoader` prefetch.
   - Automatically disables activation checkpointing on 8-chip `v5e-8` (`--grad_checkpoint auto`) since 1B fits in ~2 GB/chip static HBM, maximizing MFU.
   - Saves rotated DCP checkpoints (`--keep_checkpoints 2`), caches compiled XLA graphs (`--xla_cache_dir`), and stops cleanly at `--max_runtime_minutes 510` (8.5h) before Kaggle's 9h cutoff.

---

## 2. Kaggle Notebook Setup

Select **Accelerator: TPU VM v5e-8** and toggle **Internet: ON** in Kaggle Notebook Session options, then run:

```bash
# Install slim CPU PyTorch + PyTorch/XLA for TPU if not healthy (avoids ~2.5GB CUDA bloat on container disk)
python -c "import torch, torch_xla" 2>/dev/null || (
  rm -rf /usr/local/lib/python*/dist-packages/~* && \
  pip install -q --no-cache-dir "torch==2.9.0+cpu" "torch_xla[tpu]==2.9.0" \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -f https://storage.googleapis.com/libtpu-releases/index.html
)

# Install lightweight dataset/tokenizer/export dependencies
pip install -q --no-cache-dir -r requirements-tpu.txt
```

*(Optional, for Pallas FlashAttention if not preinstalled on your Kaggle VM image:)*
```bash
pip install -q --pre 'torch_xla[pallas]' \
  --index-url https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/ \
  --find-links https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

---

## 3. Recommended Training Commands

### A. Quick Smoke Test (64M on `pretrain_t2t_mini.jsonl`)
```bash
cd trainer
python train_tpu.py \
  --stage pretrain \
  --preset 64m \
  --data_path ../dataset/pretrain_t2t_mini.jsonl \
  --max_seq_len 1024 \
  --batch_size 64 \
  --accumulation_steps 1 \
  --epochs 1 \
  --xla_cache_dir /kaggle/working/xla_cache
```

### B. 1B Pretraining on 20B Tokens (Streaming HuggingFace Corpus Across Kaggle Sessions)
Streaming avoids storing ~80 GB of binary data on Kaggle's ~20 GB `/kaggle/working` disk:
```bash
cd trainer
python train_tpu.py \
  --stage pretrain \
  --preset 1b-tpu \
  --data_path HuggingFaceFW/fineweb-edu \
  --hf_config sample-100BT \
  --data_format streaming \
  --max_seq_len 2048 \
  --batch_size 32 \
  --accumulation_steps 4 \
  --learning_rate 3e-4 \
  --warmup_ratio 0.03 \
  --max_tokens 20000000000 \
  --max_runtime_minutes 510 \
  --from_resume 1 \
  --save_interval 500 \
  --keep_checkpoints 2 \
  --xla_cache_dir /kaggle/working/xla_cache \
  --ckpt_dir /kaggle/working/checkpoints_tpu \
  --save_dir /kaggle/working/out
```

> **Tip for Multi-Week Kaggle Quota (20 hrs/week):**
> At the end of each Kaggle session (after `--max_runtime_minutes 510` saves cleanly), save the notebook output (`checkpoints_tpu/` + `xla_cache/`) as a Kaggle Dataset or commit output, attach it to the next session, and re-run with `--from_resume 1`.

### C. Pre-Pack Local JSONL Data into Memmap Shards (Fastest Throughput)
If using a mounted Kaggle Dataset (e.g., `/kaggle/input/...`):
```bash
cd scripts
python prepare_packed_data.py \
  --input /kaggle/input/minimind-dataset/pretrain_t2t.jsonl \
  --output_dir /kaggle/working/packed_pretrain \
  --stage pretrain \
  --seq_len 2048

cd ../trainer
python train_tpu.py \
  --stage pretrain \
  --preset 1b-tpu \
  --data_path /kaggle/working/packed_pretrain \
  --data_format memmap \
  --max_seq_len 2048 \
  --batch_size 32 \
  --accumulation_steps 4 \
  --from_resume 1
```

### D. Multilingual Instruct (`SFT -> DPO`) & Export `minimind-tpu-instruct`
See [minimind_tpu_instruct.md](minimind_tpu_instruct.md) for the full end-to-end guide, or run:
```bash
cd trainer
python train_tpu.py \
  --stage sft \
  --preset 1b-tpu \
  --from_weight pretrain \
  --mix_config ../configs/kaggle_sft_mix.json \
  --max_seq_len 2048 \
  --batch_size 32 \
  --accumulation_steps 2 \
  --learning_rate 1.5e-5 \
  --max_steps 5000 \
  --save_dir /kaggle/working/out

python train_tpu.py \
  --stage dpo \
  --preset 1b-tpu \
  --from_weight full_sft \
  --mix_config ../configs/kaggle_dpo_mix.json \
  --max_seq_len 2048 \
  --batch_size 16 \
  --accumulation_steps 4 \
  --learning_rate 5e-7 \
  --beta 0.1 \
  --max_steps 2000 \
  --save_dir /kaggle/working/out \
  --export_hf /kaggle/working/minimind-tpu-instruct \
  --model_name minimind-tpu-instruct

# Or manually export an existing .pth checkpoint as a full HuggingFace Instruct bundle:
cd ../scripts
python convert_model.py \
  --mode export_instruct \
  --preset 1b-tpu \
  --torch_path /kaggle/working/out/dpo_2048.pth \
  --hf_path /kaggle/working/minimind-tpu-instruct
```
