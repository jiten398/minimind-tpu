# Training MiniMind on English, Hindi, Odia, Science, Physics, Code & GK (Kaggle Datasets + TPU `v5e-8`)

## Why a Custom Multilingual Tokenizer Is Essential First

MiniMind's built-in `model/tokenizer.json` has a `6,400`-token Chinese/English vocabulary. Measured compression ratios on sample text:
- English: **~3.00 chars/token**
- Python Code: **~2.39 chars/token**
- Hindi (Devanagari): **~0.51 chars/token** (~2 tokens per character)
- Odia: **~0.37 chars/token** (~2.7 tokens per character — raw UTF-8 byte fallback)

Training directly on the `6,400` tokenizer wastes **6–8×** sequence capacity and TPU FLOPs on Hindi and Odia. Training a balanced **`32,000`-vocab** multilingual BPE tokenizer first (`250 × 128`, TPU MXU-aligned and `int16`-memmap compatible) keeps embedding overhead small (~6.4% of a 1B model) while giving English, Hindi, Odia, and Code high token efficiency.

---

## Step 1: Attach Kaggle Datasets & Auto-Discover Mix Manifests

In your Kaggle TPU `v5e-8` notebook, attach datasets via **+ Add Input** (any `.csv`, `.parquet`, `.jsonl`, `.json`, or `.txt` datasets for English chat, Hindi corpus/QA, Odia news/Wiki, Physics/Science QA, Python/Code, and GK).

Run the auto-scanner inside the repo:
```bash
cd scripts
python discover_kaggle_datasets.py --input_dir /kaggle/input --out_dir ../configs
```
This scans `/kaggle/input/*`, detects script/domain (`en`, `hi`, `or`, `code`, `science_gk`), detects SFT vs. Pretrain columns automatically, and writes:
- `../configs/discovered_pretrain_mix.json`
- `../configs/discovered_sft_mix.json`

You can edit weights in those JSONs (recommended defaults: `en: 30%`, `hi: 20%`, `or: 15%`, `code: 15%`, `science_gk: 20%`) or combine them with streaming HuggingFace sources from [kaggle_multilingual_mix.json](file:///C:/Users/jiten/.gemini/antigravity/scratch/minimind/configs/kaggle_multilingual_mix.json).

---

## Step 2: Train the Multilingual `32,000`-Vocab Tokenizer

```bash
cd trainer
python train_tokenizer.py \
  --mix_config ../configs/discovered_pretrain_mix.json \
  --output_dir ../model_multilingual \
  --vocab_size 32000 \
  --max_samples 300000
```
*(Or pass `--mix_config ../configs/kaggle_multilingual_mix.json` if streaming from HuggingFace.)*

`train_tokenizer.py` samples proportionally from every source in your mix so Hindi and Odia get balanced BPE merges, preserves MiniMind's `<|im_start|>`, `<|im_end|>`, `<think>`, and `<tool_call>` chat template, and prints compression benchmarks for English, Hindi, Odia, Physics, and Python code.

---

## Step 3: Pretrain `1b-tpu` on `TPU v5e-8` (Auto-Syncs `vocab_size`)

`train_tpu.py` automatically detects `vocab_size=32000` from `--tokenizer_path ../model_multilingual`, accepts any mix JSON directly, and stops cleanly before Kaggle's 9-hour cutoff:

```bash
cd trainer
python train_tpu.py \
  --stage pretrain \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --mix_config ../configs/discovered_pretrain_mix.json \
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

*(Optional speed boost for repeated runs: pre-pack a fixed shard set into zero-copy memmap with `scripts/prepare_packed_data.py --mix_config ... --tokenizer_path ../model_multilingual --output_dir /kaggle/working/packed_pretrain`.)*

---

## Step 4: Instruction / Chat Fine-Tuning (SFT) & Export

Once pretraining finishes (or reaches your target checkpoint), fine-tune on your SFT mix (English chat + Hindi/Odia instruction + Python code + Physics/Science/GK Q&A):

```bash
cd trainer
python train_tpu.py \
  --stage sft \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --from_weight pretrain \
  --mix_config ../configs/discovered_sft_mix.json \
  --max_seq_len 2048 \
  --batch_size 32 \
  --accumulation_steps 2 \
  --learning_rate 1e-5 \
  --max_steps 5000 \
  --save_dir /kaggle/working/out \
  --ckpt_dir /kaggle/working/checkpoints_tpu
```

Convert to HuggingFace `Qwen3ForCausalLM` or test locally:
```bash
cd ../scripts
python convert_model.py \
  --mode torch2hf \
  --preset 1b-tpu \
  --tokenizer_path ../model_multilingual \
  --torch_path /kaggle/working/out/full_sft_2048.pth \
  --hf_path /kaggle/working/minimind-1b-multilingual-hf
```
