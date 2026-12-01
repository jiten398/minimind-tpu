#!/usr/bin/env bash
set -euo pipefail

# Kaggle TPU v5e-8 recommended environment settings
export PJRT_DEVICE=TPU
export XLA_USE_SPMD=1
export TOKENIZERS_PARALLELISM=false

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}/trainer"

STAGE="${STAGE:-pretrain}"            # pretrain | sft
PRESET="${PRESET:-1b-tpu}"           # 64m | 198m-moe | 1b-tpu
DATA_PATH="${DATA_PATH:-../dataset/pretrain_t2t_mini.jsonl}"
DATA_FORMAT="${DATA_FORMAT:-auto}"   # auto | memmap | packed_jsonl | streaming
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
BATCH_SIZE="${BATCH_SIZE:-32}"       # Global batch size across 8 chips (4 seqs/chip)
ACCUM_STEPS="${ACCUM_STEPS:-4}"      # 32 * 2048 * 4 = 262,144 tokens/opt_step
LR="${LR:-3e-4}"
MAX_TOKENS="${MAX_TOKENS:-20000000000}"  # 20B Chinchilla target
MAX_MINUTES="${MAX_MINUTES:-510}"        # Auto-stop at 8.5h for Kaggle 9h session limit
FROM_RESUME="${FROM_RESUME:-1}"

python train_tpu.py \
  --stage "${STAGE}" \
  --preset "${PRESET}" \
  --data_path "${DATA_PATH}" \
  --data_format "${DATA_FORMAT}" \
  --max_seq_len "${MAX_SEQ_LEN}" \
  --batch_size "${BATCH_SIZE}" \
  --accumulation_steps "${ACCUM_STEPS}" \
  --learning_rate "${LR}" \
  --warmup_ratio 0.03 \
  --grad_checkpoint auto \
  --max_tokens "${MAX_TOKENS}" \
  --max_runtime_minutes "${MAX_MINUTES}" \
  --from_resume "${FROM_RESUME}" \
  --save_interval 500 \
  --log_interval 20 \
  --keep_checkpoints 2 \
  --xla_cache_dir /kaggle/working/xla_cache \
  --ckpt_dir /kaggle/working/checkpoints_tpu \
  --save_dir /kaggle/working/out \
  "$@"
