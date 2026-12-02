#!/usr/bin/env bash
set -euo pipefail

# End-to-end post-pretraining instruct alignment pipeline on Kaggle TPU v5e-8:
#   1) Discover /kaggle/input datasets (if present)
#   2) Train 32k multilingual tokenizer (if not already present)
#   3) Multilingual Instruct SFT (configs/kaggle_sft_mix.json)
#   4) Preference Alignment DPO (configs/kaggle_dpo_mix.json) + export /kaggle/working/minimind-tpu-instruct

export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

PRESET="${PRESET:-1b-tpu}"
WORK_DIR="${WORK_DIR:-/kaggle/working}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${ROOT_DIR}/model_multilingual}"
SFT_MIX="${SFT_MIX:-${ROOT_DIR}/configs/kaggle_sft_mix.json}"
DPO_MIX="${DPO_MIX:-${ROOT_DIR}/configs/kaggle_dpo_mix.json}"
PRETRAIN_MIX="${PRETRAIN_MIX:-${ROOT_DIR}/configs/kaggle_multilingual_mix.json}"
SFT_STEPS="${SFT_STEPS:-5000}"
DPO_STEPS="${DPO_STEPS:-2000}"
EXPORT_DIR="${EXPORT_DIR:-${WORK_DIR}/minimind-tpu-instruct}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-0}"
FROM_WEIGHT="${FROM_WEIGHT:-auto}"
PRETRAIN_TOKENS="${PRETRAIN_TOKENS:-20000000000}"

if [[ -d "/kaggle/input" ]] && [[ -n "$(ls -A /kaggle/input 2>/dev/null || true)" ]]; then
  echo "[Instruct] Discovering /kaggle/input datasets..."
  "${PYTHON_BIN}" "${ROOT_DIR}/scripts/discover_kaggle_datasets.py" --input_dir /kaggle/input --out_dir "${ROOT_DIR}/configs" || true
  if [[ -s "${ROOT_DIR}/configs/discovered_pretrain_mix.json" ]] && grep -q '"path"' "${ROOT_DIR}/configs/discovered_pretrain_mix.json"; then
    PRETRAIN_MIX="${ROOT_DIR}/configs/discovered_pretrain_mix.json"
  fi
  if [[ -s "${ROOT_DIR}/configs/discovered_sft_mix.json" ]] && grep -q '"path"' "${ROOT_DIR}/configs/discovered_sft_mix.json"; then
    SFT_MIX="${ROOT_DIR}/configs/discovered_sft_mix.json"
  fi
  if [[ -s "${ROOT_DIR}/configs/discovered_dpo_mix.json" ]] && grep -q '"path"' "${ROOT_DIR}/configs/discovered_dpo_mix.json"; then
    DPO_MIX="${ROOT_DIR}/configs/discovered_dpo_mix.json"
  fi
fi

if [[ ! -f "${TOKENIZER_DIR}/tokenizer.json" ]]; then
  echo "[Instruct] Training 32,000-vocab multilingual tokenizer -> ${TOKENIZER_DIR}"
  "${PYTHON_BIN}" "${ROOT_DIR}/trainer/train_tokenizer.py" \
    --mix_config "${PRETRAIN_MIX}" \
    --output_dir "${TOKENIZER_DIR}" \
    --vocab_size 32000 \
    --max_samples 300000
fi

cd "${ROOT_DIR}/trainer"

if [[ "${SKIP_PRETRAIN}" == "0" ]]; then
  echo "[Instruct] Stage 1/3: Pretraining ${PRESET} (${PRETRAIN_TOKENS} tokens)..."
  "${PYTHON_BIN}" train_tpu.py \
    --stage pretrain \
    --preset "${PRESET}" \
    --tokenizer_path "${TOKENIZER_DIR}" \
    --mix_config "${PRETRAIN_MIX}" \
    --from_weight none \
    --max_seq_len 2048 \
    --batch_size 32 \
    --accumulation_steps 4 \
    --learning_rate 3e-4 \
    --max_tokens "${PRETRAIN_TOKENS}" \
    --max_runtime_minutes 510 \
    --from_resume 1 \
    --save_interval 500 \
    --xla_cache_dir "${WORK_DIR}/xla_cache" \
    --ckpt_dir "${WORK_DIR}/checkpoints_tpu" \
    --save_dir "${WORK_DIR}/out"
fi

echo "[Instruct] Stage 2/3: Multilingual Instruction SFT (${SFT_STEPS} steps)..."
"${PYTHON_BIN}" train_tpu.py \
  --stage sft \
  --preset "${PRESET}" \
  --tokenizer_path "${TOKENIZER_DIR}" \
  --mix_config "${SFT_MIX}" \
  --from_weight "${FROM_WEIGHT}" \
  --max_seq_len 2048 \
  --batch_size 32 \
  --accumulation_steps 2 \
  --learning_rate 1.5e-5 \
  --max_steps "${SFT_STEPS}" \
  --max_runtime_minutes 510 \
  --from_resume 1 \
  --save_interval 500 \
  --xla_cache_dir "${WORK_DIR}/xla_cache" \
  --ckpt_dir "${WORK_DIR}/checkpoints_tpu" \
  --save_dir "${WORK_DIR}/out"

echo "[Instruct] Stage 3/3: DPO Preference Alignment (${DPO_STEPS} steps) & HF Export -> ${EXPORT_DIR}..."
"${PYTHON_BIN}" train_tpu.py \
  --stage dpo \
  --preset "${PRESET}" \
  --tokenizer_path "${TOKENIZER_DIR}" \
  --mix_config "${DPO_MIX}" \
  --from_weight full_sft \
  --save_weight dpo \
  --max_seq_len 2048 \
  --batch_size 16 \
  --accumulation_steps 4 \
  --learning_rate 5e-7 \
  --beta 0.1 \
  --max_steps "${DPO_STEPS}" \
  --max_runtime_minutes 510 \
  --from_resume 1 \
  --save_interval 500 \
  --xla_cache_dir "${WORK_DIR}/xla_cache" \
  --ckpt_dir "${WORK_DIR}/checkpoints_tpu" \
  --save_dir "${WORK_DIR}/out" \
  --export_hf "${EXPORT_DIR}" \
  --model_name minimind-tpu-instruct

echo "[Instruct] Done! Exported HuggingFace Instruct bundle at: ${EXPORT_DIR}"
