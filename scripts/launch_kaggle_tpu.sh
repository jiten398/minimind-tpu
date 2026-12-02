#!/usr/bin/env bash
set -euo pipefail

# Kaggle TPU v5e-8 recommended environment settings (train_tpu.py enables SPMD via xr.use_spmd())
export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}/trainer"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

STAGE="${STAGE:-pretrain}"            # pretrain | sft | dpo
PRESET="${PRESET:-1b-tpu}"           # 64m | 198m-moe | 1b-tpu
DATA_FORMAT="${DATA_FORMAT:-auto}"   # auto | memmap | packed_jsonl | streaming | mix
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
TOKENIZER_PATH="${TOKENIZER_PATH:-../model}"
MAX_MINUTES="${MAX_MINUTES:-510}"        # Auto-stop at 8.5h for Kaggle 9h session limit
FROM_RESUME="${FROM_RESUME:-1}"
FROM_WEIGHT="${FROM_WEIGHT:-auto}"
SAVE_WEIGHT="${SAVE_WEIGHT:-}"
EXPORT_HF="${EXPORT_HF:-}"
MODEL_NAME="${MODEL_NAME:-minimind-tpu-instruct}"

if [[ "${STAGE}" == "pretrain" ]]; then
  DATA_PATH="${DATA_PATH:-../configs/kaggle_multilingual_mix.json}"
  BATCH_SIZE="${BATCH_SIZE:-32}"
  ACCUM_STEPS="${ACCUM_STEPS:-4}"
  LR="${LR:-3e-4}"
  MAX_TOKENS="${MAX_TOKENS:-20000000000}"
  MAX_STEPS="${MAX_STEPS:-0}"
elif [[ "${STAGE}" == "sft" ]]; then
  DATA_PATH="${DATA_PATH:-../configs/kaggle_sft_mix.json}"
  BATCH_SIZE="${BATCH_SIZE:-32}"
  ACCUM_STEPS="${ACCUM_STEPS:-2}"
  LR="${LR:-1.5e-5}"
  MAX_TOKENS="${MAX_TOKENS:-0}"
  MAX_STEPS="${MAX_STEPS:-5000}"
elif [[ "${STAGE}" == "dpo" ]]; then
  DATA_PATH="${DATA_PATH:-../configs/kaggle_dpo_mix.json}"
  BATCH_SIZE="${BATCH_SIZE:-16}"
  ACCUM_STEPS="${ACCUM_STEPS:-4}"
  LR="${LR:-5e-7}"
  MAX_TOKENS="${MAX_TOKENS:-0}"
  MAX_STEPS="${MAX_STEPS:-2000}"
  EXPORT_HF="${EXPORT_HF:-/kaggle/working/minimind-tpu-instruct}"
else
  echo "Unsupported STAGE=${STAGE} (expected pretrain | sft | dpo)" >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "${SAVE_WEIGHT}" ]]; then
  EXTRA_ARGS+=(--save_weight "${SAVE_WEIGHT}")
fi
if [[ -n "${EXPORT_HF}" ]]; then
  EXTRA_ARGS+=(--export_hf "${EXPORT_HF}" --model_name "${MODEL_NAME}")
fi

"${PYTHON_BIN}" train_tpu.py \
  --stage "${STAGE}" \
  --preset "${PRESET}" \
  --tokenizer_path "${TOKENIZER_PATH}" \
  --data_path "${DATA_PATH}" \
  --data_format "${DATA_FORMAT}" \
  --from_weight "${FROM_WEIGHT}" \
  --max_seq_len "${MAX_SEQ_LEN}" \
  --batch_size "${BATCH_SIZE}" \
  --accumulation_steps "${ACCUM_STEPS}" \
  --learning_rate "${LR}" \
  --max_steps "${MAX_STEPS}" \
  --max_tokens "${MAX_TOKENS}" \
  --max_runtime_minutes "${MAX_MINUTES}" \
  --from_resume "${FROM_RESUME}" \
  --save_interval 500 \
  --log_interval 20 \
  --keep_checkpoints 2 \
  --xla_cache_dir /kaggle/working/xla_cache \
  --ckpt_dir /kaggle/working/checkpoints_tpu \
  --save_dir /kaggle/working/out \
  "${EXTRA_ARGS[@]}" \
  "$@"
