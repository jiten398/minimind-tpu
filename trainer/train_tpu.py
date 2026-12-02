"""Kaggle TPU v5e-8 / v3-8 / v5e-1 optimized SPMD + FSDPv2 trainer for MiniMind."""

import argparse
import math
import os
import sys
import time
import warnings

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.kaggle_sources import is_mix_manifest
from dataset.lm_dataset import (
    MemmapPackedDataset,
    NormalizedDPODataset,
    PackedPretrainDataset,
    PackedSFTDataset,
    StreamingDPODataset,
    StreamingPackedIterableDataset,
)
from trainer.tpu_utils import (
    SessionBudgetGuard,
    create_spmd_mesh,
    export_dcp_to_pth,
    get_xla_device,
    is_tpu_master,
    load_spmd_checkpoint,
    probe_pallas_flash_attention,
    save_spmd_checkpoint,
    set_model_attn_impl,
    setup_tpu_env,
    shard_batch,
    wait_device_ops,
    wrap_dataloader_spmd,
    wrap_model_fsdp_v2,
    xla_sync,
)
from trainer.trainer_utils import (
    Logger,
    SkipBatchSampler,
    add_model_args,
    build_config_from_args,
    estimate_flops_per_token,
    get_lr,
    get_model_params,
    setup_seed,
)

warnings.filterwarnings("ignore")


STAGE_DEFAULTS = {
    "pretrain": {"from_weight": "none", "save_weight": "pretrain", "lr": 3e-4, "warmup_ratio": 0.03},
    "sft": {"from_weight": "pretrain", "save_weight": "full_sft", "lr": 1.5e-5, "warmup_ratio": 0.05},
    "dpo": {"from_weight": "full_sft", "save_weight": "dpo", "lr": 5e-7, "warmup_ratio": 0.10},
}


def parse_args():
    parser = argparse.ArgumentParser(description="MiniMind TPU SPMD/FSDPv2 Trainer")
    add_model_args(parser)
    parser.add_argument("--stage", type=str, default="pretrain", choices=["pretrain", "sft", "dpo"],
                        help="训练阶段（pretrain=预训练，sft=指令微调，dpo=偏好对齐）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl",
                        help="数据路径（.jsonl、memmap目录、mix清单.json、Kaggle目录、或HuggingFace数据集名）")
    parser.add_argument("--mix_config", type=str, default=None,
                        help="多数据源混合清单JSON路径（用于按权重混合English/Hindi/Odia/Science/Code等）")
    parser.add_argument("--data_format", type=str, default="auto",
                        choices=["auto", "memmap", "packed_jsonl", "streaming", "mix"],
                        help="数据加载模式（auto自动检测memmap/mix/jsonl/流式）")
    parser.add_argument("--hf_config", type=str, default=None, help="HuggingFace流式数据集子配置名")
    parser.add_argument("--hf_split", type=str, default="train", help="HuggingFace流式数据集split")
    parser.add_argument("--text_field", type=str, default="text", help="预训练文本字段名")
    parser.add_argument("--tokenizer_path", type=str, default="../model", help="Tokenizer目录")
    parser.add_argument("--save_dir", type=str, default="../out", help="导出单文件权重目录")
    parser.add_argument("--ckpt_dir", type=str, default="../checkpoints_tpu", help="SPMD断点目录")
    parser.add_argument("--save_weight", type=str, default=None, help="权重前缀名（默认按stage: pretrain/full_sft/dpo）")
    parser.add_argument("--from_weight", type=str, default="auto", help="初始权重前缀名或.pth路径（auto按stage解析）")
    parser.add_argument("--ref_weight", type=str, default=None, help="DPO参考模型权重前缀名或.pth路径（默认同from_weight）")
    parser.add_argument("--from_resume", type=int, default=0, choices=[0, 1], help="是否从最新TPU断点恢复")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--max_steps", type=int, default=0, help="最大优化器更新步数（0表示不限制）")
    parser.add_argument("--max_tokens", type=int, default=0, help="最大训练token数（如20000000000表示20B）")
    parser.add_argument("--batch_size", type=int, default=32, help="全局per-step batch size（需能被TPU核心数整除）")
    parser.add_argument("--accumulation_steps", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--max_seq_len", type=int, default=2048, help="打包序列长度（建议128倍数如1024/2048）")
    parser.add_argument("--learning_rate", type=float, default=None, help="峰值学习率（默认: pretrain=3e-4, sft=1.5e-5, dpo=5e-7）")
    parser.add_argument("--warmup_ratio", type=float, default=None, help="线性warmup比例（默认按stage: 0.03/0.05/0.10）")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO KL惩罚系数 beta")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="AdamW权重衰减")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="全局梯度裁剪阈值")
    parser.add_argument("--grad_checkpoint", type=str, default="auto", choices=["auto", "0", "1"],
                        help="激活重计算（auto在v5e-8自动关闭以最大化MFU，单芯1B自动开启）")
    parser.add_argument("--tp_size", type=int, default=1, help="张量并行维度（默认1即纯FSDPv2）")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader CPU工作进程数")
    parser.add_argument("--log_interval", type=int, default=20, help="日志打印间隔（优化器步数）")
    parser.add_argument("--save_interval", type=int, default=500, help="断点保存间隔（优化器步数）")
    parser.add_argument("--keep_checkpoints", type=int, default=2, help="保留最近N个断点目录以节省磁盘")
    parser.add_argument("--export_pth", type=int, default=1, choices=[0, 1], help="保存/结束时是否合并导出.pth文件")
    parser.add_argument("--export_hf", type=str, default="", help="结束时导出HuggingFace Instruct目录（如 ../minimind-tpu-instruct）")
    parser.add_argument("--hf_format", type=str, default="qwen3", choices=["qwen3", "minimind"], help="导出HuggingFace架构格式")
    parser.add_argument("--hf_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"], help="导出HuggingFace权重精度")
    parser.add_argument("--model_name", type=str, default="minimind-tpu-instruct", help="导出Model Card模型名称")
    parser.add_argument("--max_runtime_minutes", type=float, default=510.0,
                        help="单次运行时间上限（分钟，默认510适应Kaggle 9小时限制；0为不限制）")
    parser.add_argument("--xla_cache_dir", type=str, default="../xla_cache", help="XLA持久化编译缓存目录")
    parser.add_argument("--no_spmd", action="store_true", help="禁用SPMD（仅调试用）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用SwanLab/WandB日志")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-TPU", help="实验项目名")
    return parser.parse_args()


def detect_data_format(data_path: str, requested: str, mix_config: str = None, stage: str = "pretrain") -> str:
    if mix_config:
        return "mix"
    if requested != "auto":
        return requested
    if os.path.isdir(data_path) and os.path.exists(os.path.join(data_path, "meta.json")):
        return "memmap"
    if is_mix_manifest(data_path):
        return "mix"
    local_exts = (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".parquet") if stage == "dpo" else (".jsonl",)
    if os.path.isfile(data_path) and data_path.lower().endswith(local_exts):
        # Packed/normalized in-memory works fast for <=2.5 GB local files; larger or multi-file inputs stream cleanly.
        return "packed_jsonl" if os.path.getsize(data_path) <= 2_500_000_000 else "streaming"
    return "streaming"


def build_dataset(args, tokenizer, data_format: str, skip_blocks: int = 0):
    if args.stage == "dpo":
        if data_format == "packed_jsonl":
            return NormalizedDPODataset(args.data_path, tokenizer, seq_len=args.max_seq_len), False
        return (
            StreamingDPODataset(
                source=args.mix_config or args.data_path,
                tokenizer=tokenizer,
                seq_len=args.max_seq_len,
                hf_split=args.hf_split,
                hf_config=args.hf_config,
                skip_samples=skip_blocks,
                mix_config=(args.mix_config or (args.data_path if data_format == "mix" else None)),
                seed=args.seed,
            ),
            True,
        )

    if data_format == "memmap":
        return MemmapPackedDataset(args.data_path), False
    if data_format == "packed_jsonl":
        if args.stage == "sft":
            return PackedSFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len), False
        return PackedPretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len), False
    return (
        StreamingPackedIterableDataset(
            source=args.mix_config or args.data_path,
            tokenizer=tokenizer,
            seq_len=args.max_seq_len,
            stage=args.stage,
            text_field=args.text_field,
            hf_split=args.hf_split,
            hf_config=args.hf_config,
            skip_blocks=skip_blocks,
            mix_config=(args.mix_config or (args.data_path if data_format == "mix" else None)),
            seed=args.seed,
        ),
        True,
    )


def _resolve_weight_path(save_dir: str, weight_spec: str, lm_config) -> str | None:
    if not weight_spec or weight_spec == "none":
        return None
    if os.path.isfile(weight_spec):
        return weight_spec
    moe_suffix = "_moe" if lm_config.use_moe else ""
    candidate = os.path.join(save_dir, f"{weight_spec}_{lm_config.hidden_size}{moe_suffix}.pth")
    if not os.path.exists(candidate):
        raise FileNotFoundError(f"Initial weight not found: {candidate}")
    return candidate


def _init_tpu_model(lm_config, attn_impl: str, mesh, num_devices: int, grad_checkpoint: str, weight_path: str | None = None, frozen: bool = False):
    from model.model_minimind import MiniMindForCausalLM

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = MiniMindForCausalLM(lm_config)
    finally:
        torch.set_default_dtype(prev_dtype)

    if weight_path is not None:
        weights = torch.load(weight_path, map_location="cpu")
        model.load_state_dict(weights, strict=False)
        model = model.to(torch.bfloat16)

    set_model_attn_impl(model, attn_impl)
    if frozen:
        model.eval()
        model.requires_grad_(False)

    wrapped, use_dcp, use_ckpt = wrap_model_fsdp_v2(
        model,
        mesh=mesh,
        num_devices=num_devices,
        grad_checkpoint=("0" if frozen else grad_checkpoint),
    )
    if frozen:
        wrapped.eval()
        wrapped.requires_grad_(False)
    return wrapped, use_dcp, use_ckpt


def _compute_sequence_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Memory-efficient per-token log p(labels | logits) without extra log_softmax tensor allocation."""
    vocab_size = logits.size(-1)
    nll = F.cross_entropy(
        logits.float().reshape(-1, vocab_size),
        labels.reshape(-1),
        reduction="none",
    ).reshape(labels.shape)
    return -nll


def _compute_dpo_step_loss(model, ref_model, batch, mesh, num_devices: int, lm_config, beta: float):
    bsz, seq_len = batch["x_chosen"].shape
    # Interleave [chosen_i, rejected_i] so SPMD ("fsdp", None) gives every chip balanced pairs.
    x = torch.stack([batch["x_chosen"], batch["x_rejected"]], dim=1).reshape(bsz * 2, seq_len)
    y = torch.stack([batch["y_chosen"], batch["y_rejected"]], dim=1).reshape(bsz * 2, seq_len)
    mask = torch.stack([batch["mask_chosen"], batch["mask_rejected"]], dim=1).reshape(bsz * 2, seq_len).float()
    x, y, mask = shard_batch((x, y, mask), mesh, num_devices)

    with torch.no_grad():
        ref_logits = ref_model(x).logits
        ref_lp = (_compute_sequence_log_probs(ref_logits, y) * mask).sum(dim=1)

    outputs = model(x)
    policy_lp = (_compute_sequence_log_probs(outputs.logits, y) * mask).sum(dim=1)

    pi_pairs = policy_lp.view(bsz, 2)
    ref_pairs = ref_lp.view(bsz, 2)
    pi_logratios = pi_pairs[:, 0] - pi_pairs[:, 1]
    ref_logratios = ref_pairs[:, 0] - ref_pairs[:, 1]
    dpo_loss = -F.logsigmoid(beta * (pi_logratios - ref_logratios)).mean()

    chosen_rewards = beta * (pi_pairs[:, 0] - ref_pairs[:, 0]).detach()
    rejected_rewards = beta * (pi_pairs[:, 1] - ref_pairs[:, 1]).detach()
    reward_acc = (chosen_rewards > rejected_rewards).float().mean().detach()
    reward_margin = (chosen_rewards - rejected_rewards).mean().detach()
    aux_loss = outputs.aux_loss if lm_config.use_moe else dpo_loss.new_zeros(())
    return dpo_loss, aux_loss, reward_acc, reward_margin


def _maybe_export_hf(args, out_pth: str, lm_config) -> None:
    if not args.export_hf or not is_tpu_master():
        return
    from scripts.convert_model import export_instruct_hf_bundle

    hf_dtype = torch.bfloat16 if args.hf_dtype == "bfloat16" else torch.float16
    export_instruct_hf_bundle(
        torch_path=out_pth,
        hf_path=args.export_hf,
        lm_config=lm_config,
        tokenizer_dir=args.tokenizer_path,
        hf_format=args.hf_format,
        dtype=hf_dtype,
        model_name=args.model_name,
    )


def main():
    args = parse_args()
    defaults = STAGE_DEFAULTS[args.stage]
    save_weight = args.save_weight or defaults["save_weight"]
    resolved_from = defaults["from_weight"] if args.from_weight == "auto" else args.from_weight
    learning_rate = args.learning_rate if args.learning_rate is not None else defaults["lr"]
    warmup_ratio = args.warmup_ratio if args.warmup_ratio is not None else defaults["warmup_ratio"]

    # Must initialize XLA persistent cache and SPMD env before creating any XLA tensors.
    setup_tpu_env(xla_cache_dir=args.xla_cache_dir, spmd=not args.no_spmd)
    setup_seed(args.seed)

    mesh, num_devices = create_spmd_mesh(tp_size=args.tp_size) if not args.no_spmd else (None, 1)
    device = get_xla_device()

    if args.batch_size % num_devices != 0:
        raise ValueError(
            f"Global --batch_size ({args.batch_size}) must be divisible by TPU device count ({num_devices})"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    lm_config = build_config_from_args(args)
    if args.vocab_size is None and len(tokenizer) != lm_config.vocab_size:
        lm_config.vocab_size = len(tokenizer)
        Logger(f"[TPU] Synced vocab_size={lm_config.vocab_size} from tokenizer {args.tokenizer_path}")
    elif lm_config.vocab_size < len(tokenizer):
        raise ValueError(
            f"--vocab_size ({lm_config.vocab_size}) is smaller than tokenizer length ({len(tokenizer)})."
        )
    moe_suffix = "_moe" if lm_config.use_moe else ""
    ckpt_root = os.path.join(args.ckpt_dir, f"{save_weight}_{lm_config.hidden_size}{moe_suffix}")
    os.makedirs(args.save_dir, exist_ok=True)

    # Probe Pallas FlashAttention once before building/wrapping model.
    from model.model_minimind import normalize_attention_config

    attn_impl = probe_pallas_flash_attention(lm_config, device)
    normalize_attention_config(lm_config, attn_impl)

    weight_path = _resolve_weight_path(args.save_dir, resolved_from, lm_config)
    model, use_dcp, use_ckpt = _init_tpu_model(
        lm_config,
        attn_impl=attn_impl,
        mesh=mesh,
        num_devices=num_devices,
        grad_checkpoint=args.grad_checkpoint,
        weight_path=weight_path,
        frozen=False,
    )
    get_model_params(model, lm_config)

    ref_model = None
    if args.stage == "dpo":
        ref_spec = args.ref_weight if args.ref_weight is not None else resolved_from
        ref_weight_path = _resolve_weight_path(args.save_dir, ref_spec, lm_config)
        if ref_weight_path is None:
            Logger("[TPU] Warning: --stage dpo starting without reference weights (--from_weight none); cloning policy init.")
            ref_weight_path = weight_path
        ref_model, _, _ = _init_tpu_model(
            lm_config,
            attn_impl=attn_impl,
            mesh=mesh,
            num_devices=num_devices,
            grad_checkpoint="0",
            weight_path=ref_weight_path,
            frozen=True,
        )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    start_epoch, start_opt_step, start_batch_in_epoch, tokens_seen, wandb_id = 0, 0, 0, 0, None
    if args.from_resume == 1:
        start_epoch, start_opt_step, start_batch_in_epoch, tokens_seen, wandb_id = load_spmd_checkpoint(
            ckpt_root, model, optimizer, use_dcp=use_dcp
        )
        if start_opt_step > 0:
            Logger(
                f"[TPU] Resumed from epoch={start_epoch}, opt_step={start_opt_step}, "
                f"batch_in_epoch={start_batch_in_epoch}, tokens={tokens_seen:,}"
            )

    data_format = detect_data_format(args.data_path, args.data_format, mix_config=args.mix_config, stage=args.stage)
    initial_skip_blocks = start_batch_in_epoch * args.batch_size
    train_ds, is_streaming = build_dataset(args, tokenizer, data_format, skip_blocks=initial_skip_blocks)

    dpo_seq_mult = 2 if args.stage == "dpo" else 1
    tokens_per_batch = args.batch_size * args.max_seq_len * dpo_seq_mult
    tokens_per_opt_step = tokens_per_batch * args.accumulation_steps
    if is_streaming:
        if args.max_steps > 0:
            total_opt_steps = args.max_steps
        elif args.max_tokens > 0:
            total_opt_steps = math.ceil(args.max_tokens / tokens_per_opt_step)
        else:
            raise ValueError("Streaming dataset requires --max_tokens or --max_steps for LR scheduling.")
        batches_per_epoch = total_opt_steps * args.accumulation_steps
    else:
        batches_per_epoch = len(train_ds) // args.batch_size
        if batches_per_epoch == 0:
            raise ValueError(f"Dataset has {len(train_ds)} items, fewer than --batch_size {args.batch_size}.")
        if start_batch_in_epoch >= batches_per_epoch:
            start_epoch += 1
            start_batch_in_epoch = 0
        opt_steps_per_epoch = math.ceil(batches_per_epoch / args.accumulation_steps)
        total_opt_steps = opt_steps_per_epoch * args.epochs
        if args.max_steps > 0:
            total_opt_steps = min(total_opt_steps, args.max_steps)
        if args.max_tokens > 0:
            total_opt_steps = min(total_opt_steps, math.ceil(args.max_tokens / tokens_per_opt_step))

    Logger(
        f"[TPU] Stage={args.stage}, Devices={num_devices}, FSDPv2={use_dcp}, GradCkpt={use_ckpt}, Attn={attn_impl}, "
        f"DataFormat={data_format}, SeqLen={args.max_seq_len}, GlobalBS={args.batch_size}, Accum={args.accumulation_steps}, "
        f"LR={learning_rate:.2e}, Tokens/Step={tokens_per_opt_step:,}, TotalOptSteps={total_opt_steps:,}"
    )

    wandb = None
    if args.use_wandb and is_tpu_master():
        import swanlab as wandb
        resume = "must" if wandb_id else None
        run_name = f"MiniMind-TPU-{args.stage}-{lm_config.hidden_size}-L{lm_config.num_hidden_layers}"
        wandb.init(project=args.wandb_project, name=run_name, id=wandb_id, resume=resume)

    flops_per_token = estimate_flops_per_token(lm_config, seq_len=args.max_seq_len)
    if args.stage == "dpo":
        # DPO runs policy forward+backward (6N) plus frozen reference forward (2N) on both chosen and rejected.
        flops_per_token *= (4.0 / 3.0)
    budget_guard = SessionBudgetGuard(args.max_runtime_minutes)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = start_opt_step
    micro_step = 0
    accum_loss = torch.zeros((), dtype=torch.float32, device=device)
    accum_aux = torch.zeros((), dtype=torch.float32, device=device)
    accum_acc = torch.zeros((), dtype=torch.float32, device=device)
    accum_margin = torch.zeros((), dtype=torch.float32, device=device)

    t_log_start = time.monotonic()
    tokens_since_log = 0
    stopped_early = False

    for epoch in range(start_epoch, args.epochs):
        skip_batches = start_batch_in_epoch if epoch == start_epoch else 0
        if is_streaming:
            if epoch > start_epoch:
                train_ds, _ = build_dataset(args, tokenizer, data_format, skip_blocks=0)
            cpu_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                drop_last=True,
                pin_memory=False,
            )
        else:
            setup_seed(args.seed + epoch)
            indices = torch.randperm(len(train_ds)).tolist()
            sampler = SkipBatchSampler(indices, args.batch_size, skip_batches, drop_last=True)
            cpu_loader = DataLoader(
                train_ds,
                batch_sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=False,
            )
            if skip_batches > 0:
                Logger(f"[TPU] Epoch [{epoch + 1}/{args.epochs}]: skipped {skip_batches} batches")

        tpu_loader = wrap_dataloader_spmd(cpu_loader, device, mesh=mesh, num_devices=num_devices)
        batch_idx = skip_batches

        for batch in tpu_loader:
            batch_idx += 1
            if args.stage == "dpo":
                dpo_loss_val, aux_loss, r_acc, r_margin = _compute_dpo_step_loss(
                    model, ref_model, batch, mesh, num_devices, lm_config, args.beta
                )
                raw_loss = dpo_loss_val + aux_loss
                accum_acc = accum_acc + r_acc.float() / args.accumulation_steps
                accum_margin = accum_margin + r_margin.float() / args.accumulation_steps
            else:
                input_ids, labels, position_ids, segment_ids = shard_batch(batch, mesh, num_devices)
                res = model(
                    input_ids,
                    position_ids=position_ids,
                    segment_ids=segment_ids,
                    labels=labels,
                )
                aux_loss = res.aux_loss if lm_config.use_moe else res.loss.new_zeros(())
                raw_loss = res.loss + aux_loss

            loss = raw_loss / args.accumulation_steps
            loss.backward()

            accum_loss = accum_loss + raw_loss.detach().float() / args.accumulation_steps
            accum_aux = accum_aux + aux_loss.detach().float() / args.accumulation_steps
            micro_step += 1
            tokens_seen += tokens_per_batch
            tokens_since_log += tokens_per_batch

            if micro_step % args.accumulation_steps == 0:
                opt_step += 1
                lr = get_lr(opt_step, total_opt_steps, learning_rate, warmup_ratio)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                xla_sync()

                if opt_step % args.log_interval == 0 or opt_step >= total_opt_steps:
                    wait_device_ops()
                    elapsed = max(time.monotonic() - t_log_start, 1e-6)
                    loss_val = float(accum_loss.item())
                    aux_val = float(accum_aux.item())
                    tok_per_s = tokens_since_log / elapsed
                    achieved_tflops = (tok_per_s * flops_per_token) / 1e12
                    # Reference peak for TPU v5e-8 is ~1576 TFLOPS BF16 (~197/chip); compute relative MFU.
                    peak_tflops = 197.0 * num_devices
                    mfu_pct = 100.0 * achieved_tflops / peak_tflops
                    eta_hr = (total_opt_steps - opt_step) * tokens_per_opt_step / max(tok_per_s, 1.0) / 3600.0
                    dpo_metrics = ""
                    log_dict = {
                        "loss": loss_val,
                        "aux_loss": aux_val,
                        "learning_rate": lr,
                        "tokens_seen": tokens_seen,
                        "tokens_per_sec": tok_per_s,
                        "tflops": achieved_tflops,
                        "mfu_pct": mfu_pct,
                    }
                    if args.stage == "dpo":
                        acc_val = float(accum_acc.item())
                        margin_val = float(accum_margin.item())
                        dpo_metrics = f" acc={acc_val:.3f} margin={margin_val:.3f}"
                        log_dict["dpo_reward_acc"] = acc_val
                        log_dict["dpo_reward_margin"] = margin_val
                    Logger(
                        f"Epoch:[{epoch + 1}/{args.epochs}] Step:[{opt_step}/{total_opt_steps}] "
                        f"loss={loss_val:.4f} aux={aux_val:.4f}{dpo_metrics} lr={lr:.2e} "
                        f"tokens={tokens_seen / 1e9:.4f}B speed={tok_per_s:,.0f} tok/s "
                        f"TFLOPS={achieved_tflops:.1f} MFU={mfu_pct:.1f}% ETA={eta_hr:.2f}h"
                    )
                    if wandb and is_tpu_master():
                        wandb.log(log_dict, step=opt_step)
                    t_log_start = time.monotonic()
                    tokens_since_log = 0

                accum_loss.zero_()
                accum_aux.zero_()
                accum_acc.zero_()
                accum_margin.zero_()

                hit_save = (args.save_interval > 0 and opt_step % args.save_interval == 0)
                hit_budget = budget_guard.should_stop()
                hit_limit = (opt_step >= total_opt_steps) or (args.max_tokens > 0 and tokens_seen >= args.max_tokens)

                if hit_save or hit_budget or hit_limit:
                    run_id = getattr(wandb, "id", None) if wandb else wandb_id
                    step_dir = save_spmd_checkpoint(
                        ckpt_root=ckpt_root,
                        step=opt_step,
                        epoch=epoch,
                        model=model,
                        optimizer=optimizer,
                        tokens_seen=tokens_seen,
                        batch_in_epoch=batch_idx,
                        wandb_id=run_id,
                        keep_last_n=args.keep_checkpoints,
                        use_dcp=use_dcp,
                        num_devices=num_devices,
                    )
                    Logger(f"[TPU] Saved checkpoint at step {opt_step} -> {step_dir}")
                    if args.export_pth == 1 and (hit_budget or hit_limit) and is_tpu_master():
                        out_pth = os.path.join(args.save_dir, f"{save_weight}_{lm_config.hidden_size}{moe_suffix}.pth")
                        export_dcp_to_pth(step_dir, out_pth, dtype=torch.bfloat16)
                        Logger(f"[TPU] Exported consolidated weights -> {out_pth}")
                        if hit_limit:
                            _maybe_export_hf(args, out_pth, lm_config)
                    if hit_budget or hit_limit:
                        stopped_early = True
                        if hit_budget:
                            Logger(
                                f"[TPU] Reached --max_runtime_minutes={args.max_runtime_minutes}; "
                                f"exiting cleanly for session resume (--from_resume 1)."
                            )
                        break
            else:
                # Sync each micro-batch so XLA reuses one small forward+backward graph instead of unrolling N copies.
                xla_sync()

        if stopped_early:
            break

    if not stopped_early and opt_step > start_opt_step:
        run_id = getattr(wandb, "id", None) if wandb else wandb_id
        step_dir = save_spmd_checkpoint(
            ckpt_root=ckpt_root,
            step=opt_step,
            epoch=args.epochs,
            model=model,
            optimizer=optimizer,
            tokens_seen=tokens_seen,
            batch_in_epoch=0,
            wandb_id=run_id,
            keep_last_n=args.keep_checkpoints,
            use_dcp=use_dcp,
            num_devices=num_devices,
        )
        if args.export_pth == 1 and is_tpu_master():
            out_pth = os.path.join(args.save_dir, f"{save_weight}_{lm_config.hidden_size}{moe_suffix}.pth")
            export_dcp_to_pth(step_dir, out_pth, dtype=torch.bfloat16)
            Logger(f"[TPU] Final exported weights -> {out_pth}")
            _maybe_export_hf(args, out_pth, lm_config)


if __name__ == "__main__":
    main()
