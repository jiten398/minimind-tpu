"""PyTorch/XLA SPMD, FSDPv2, Pallas attention, and Kaggle TPU checkpoint utilities."""

import functools
import json
import os
import shutil
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


def is_xla_available() -> bool:
    try:
        import torch_xla  # noqa: F401
        return True
    except ImportError:
        return False


def setup_tpu_env(xla_cache_dir: Optional[str] = None, spmd: bool = True) -> None:
    """Configure PJRT / proxy env vars and optional persistent XLA compilation cache."""
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    no_proxy = os.environ.get("NO_PROXY", os.environ.get("no_proxy", ""))
    hosts = [h.strip() for h in no_proxy.split(",") if h.strip()]
    for req in ("localhost", "127.0.0.1", "metadata.google.internal", "169.254.169.254"):
        if req not in hosts:
            hosts.append(req)
    joined_no_proxy = ",".join(hosts)
    os.environ["NO_PROXY"] = joined_no_proxy
    os.environ["no_proxy"] = joined_no_proxy
    if not spmd:
        os.environ.pop("XLA_USE_SPMD", None)
    if xla_cache_dir:
        os.makedirs(xla_cache_dir, exist_ok=True)
        os.environ.setdefault("XLA_PERSISTENT_CACHE_PATH", xla_cache_dir)
        os.environ.setdefault("XLA_PERSISTENT_CACHE_READ_ONLY", "0")
        try:
            import torch_xla.runtime as xr
            if hasattr(xr, "initialize_cache"):
                xr.initialize_cache(xla_cache_dir, readonly=False)
        except Exception as e:
            print(f"[TPU] Persistent cache init note: {e}", flush=True)


def get_xla_device():
    import torch_xla.core.xla_model as xm
    return xm.xla_device()


def xla_sync() -> None:
    """Trigger graph execution on XLA (`torch_xla.sync()` when available, else `xm.mark_step()`)."""
    import torch_xla
    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
        return
    import torch_xla.core.xla_model as xm
    xm.mark_step()


def wait_device_ops() -> None:
    try:
        import torch_xla.core.xla_model as xm
        xm.wait_device_ops()
    except Exception:
        pass


def is_tpu_master() -> bool:
    try:
        import torch_xla.core.xla_model as xm
        return xm.is_master_ordinate()
    except Exception:
        return True


def create_spmd_mesh(tp_size: int = 1):
    """Initialize XLA SPMD mode and return a 2D ('fsdp', 'model') device mesh."""
    import torch_xla.runtime as xr
    import torch_xla.distributed.spmd as xs

    if os.environ.get("XLA_USE_SPMD") != "1":
        xr.use_spmd()
    num_devices = xr.global_runtime_device_count()
    if tp_size < 1 or num_devices % tp_size != 0:
        raise ValueError(f"num_devices={num_devices} must be divisible by tp_size={tp_size}")
    fsdp_size = num_devices // tp_size
    device_ids = np.arange(num_devices)
    mesh = xs.Mesh(device_ids, (fsdp_size, tp_size), ("fsdp", "model"))
    xs.set_global_mesh(mesh)
    return mesh, num_devices


def probe_pallas_flash_attention(config, device) -> str:
    """Verify Pallas flash_attention works on the active TPU; fall back safely to SDPA."""
    requested = getattr(config, "tpu_attn_implementation", None) or getattr(config, "attn_implementation", "auto")
    if requested != "auto":
        return requested
    if getattr(device, "type", str(device)) != "xla":
        return "sdpa"
    if config.head_dim % 128 != 0:
        return "sdpa"
    q = None
    out = None
    try:
        import jax  # noqa: F401
        from torch_xla.experimental.custom_kernel import flash_attention
        q = torch.zeros((1, 1, 128, 128), dtype=torch.bfloat16, device=device)
        out = flash_attention(q, q, q, causal=True, sm_scale=1.0 / (128 ** 0.5))
        xla_sync()
        wait_device_ops()
        return "pallas_flash"
    except Exception as e:
        if is_tpu_master():
            print(f"[TPU] Pallas flash_attention unavailable ({e}); using XLA SDPA.", flush=True)
        return "sdpa"
    finally:
        # Release unsynced probe tensors immediately if flash_attention aborted before xla_sync().
        q = None
        out = None


def set_model_attn_impl(model, attn_impl: str) -> None:
    from model.model_minimind import normalize_attention_config

    normalize_attention_config(model.config, attn_impl)
    for module in model.modules():
        if hasattr(module, "attn_impl"):
            module.attn_impl = attn_impl


def wrap_model_fsdp_v2(model, mesh, num_devices: int, grad_checkpoint: str = "auto"):
    """Move model to XLA, ensure tied embeddings & RoPE buffers, and wrap with FSDPv2 when num_devices > 1."""
    from model.model_minimind import MiniMindBlock

    device = get_xla_device()
    total_params = sum(p.numel() for p in model.parameters())
    attn_impl = (
        getattr(model.config, "tpu_attn_implementation", None)
        or getattr(model.config, "_attn_implementation", "sdpa")
    )
    if grad_checkpoint == "auto":
        # Enable activation checkpointing for >300M models when single-chip OR when falling back
        # from O(S)-memory Pallas FlashAttention to standard XLA SDPA on 16 GiB/chip TPU v5e.
        use_ckpt = (total_params > 300_000_000) and (num_devices == 1 or attn_impl != "pallas_flash")
    else:
        use_ckpt = str(grad_checkpoint).lower() in ("1", "true", "yes", "on")

    model = model.to(device)
    if model.config.tie_word_embeddings and hasattr(model, "tie_weights"):
        model.tie_weights()
    if hasattr(model, "model") and hasattr(model.model, "reset_rope_buffers"):
        model.model.reset_rope_buffers(device=device)

    if num_devices <= 1:
        if use_ckpt:
            from torch_xla.distributed.fsdp import checkpoint_module
            for i, block in enumerate(model.model.layers):
                model.model.layers[i] = checkpoint_module(block)
        xla_sync()
        return model, False, use_ckpt

    from torch_xla.distributed.fsdp import checkpoint_module
    from torch_xla.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
        SpmdFullyShardedDataParallel as FSDPv2,
    )

    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={MiniMindBlock},
    )
    def _ckpt_wrapper(m, *args, **kwargs):
        kw = dict(kwargs)
        kw.setdefault("shard_output", _fsdp_shard_output)
        return FSDPv2(checkpoint_module(m), *args, **kw)

    auto_wrapper_callable = _ckpt_wrapper if use_ckpt else None

    wrapped = FSDPv2(
        model,
        mesh=mesh,
        shard_output=_fsdp_shard_output,
        auto_wrap_policy=auto_wrap_policy,
        auto_wrapper_callable=auto_wrapper_callable,
    )
    # Materialize parameter device transfers and FSDPv2 sharding before data loading / step 1.
    xla_sync()
    return wrapped, True, use_ckpt


def _mark_sharding_inplace(tensor, mesh, spec=None):
    """Annotate tensor sharding in-place on XLA without leaking an XLAShardedTensor subclass."""
    if mesh is None or not torch.is_tensor(tensor) or tensor.ndim < 1:
        return tensor
    # In PyTorch/XLA >= 2.8, passing an XLAShardedTensor subclass through autograd/attention ops
    # can produce wrapper tensors missing `.global_tensor` when FSDPv2 later marks outputs.
    if type(tensor).__name__ == "XLAShardedTensor" and not hasattr(tensor, "global_tensor"):
        return tensor
    base = tensor.global_tensor if hasattr(tensor, "global_tensor") else tensor
    try:
        import torch_xla
        if (
            hasattr(torch_xla, "_XLAC")
            and hasattr(torch_xla._XLAC, "_get_xla_sharding_spec")
            and torch_xla._XLAC._get_xla_sharding_spec(base) != ""
        ):
            return base
    except Exception:
        pass
    target_spec = spec if spec is not None else (("fsdp",) + (None,) * (base.ndim - 1))
    import torch_xla.distributed.spmd as xs

    xs.mark_sharding(base, mesh, target_spec)
    return base


def _fsdp_shard_output(output, mesh) -> None:
    """Shard FSDPv2 forward outputs across `fsdp` for MiniMindBlock tuples and CausalLM ModelOutput."""
    if mesh is None:
        return
    target = output.logits if hasattr(output, "logits") else (output[0] if isinstance(output, tuple) else output)
    if torch.is_tensor(target) and target.ndim >= 2:
        _mark_sharding_inplace(target, mesh)


def wrap_dataloader_spmd(loader, device, mesh=None, num_devices: int = 1):
    """Wrap CPU DataLoader with PyTorch/XLA MpDeviceLoader and SPMD input_sharding when multi-chip."""
    import torch_xla.distributed.parallel_loader as pl

    input_sharding = None
    if num_devices > 1 and mesh is not None:
        import torch_xla.distributed.spmd as xs

        if hasattr(xs, "ShardingSpec"):
            input_sharding = xs.ShardingSpec(mesh, ("fsdp", None))
    if input_sharding is not None:
        return pl.MpDeviceLoader(loader, device, input_sharding=input_sharding)
    return pl.MpDeviceLoader(loader, device)


def shard_batch(batch, mesh, num_devices: int):
    """Apply ('fsdp', None) batch sharding in-place across 2D tensors without XLAShardedTensor wrappers."""
    if num_devices <= 1 or mesh is None:
        return batch

    if isinstance(batch, (tuple, list)):
        return type(batch)(
            _mark_sharding_inplace(t, mesh, ("fsdp", None)) if torch.is_tensor(t) and t.ndim == 2 else t
            for t in batch
        )
    if isinstance(batch, dict):
        return {
            k: (_mark_sharding_inplace(v, mesh, ("fsdp", None)) if torch.is_tensor(v) and v.ndim == 2 else v)
            for k, v in batch.items()
        }
    if torch.is_tensor(batch) and batch.ndim >= 2:
        return _mark_sharding_inplace(batch, mesh)
    return batch


def strip_wrapper_prefixes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip FSDPv2 / checkpoint_module wrapper key segments for portable .pth export."""
    cleaned = {}
    for k, v in state_dict.items():
        nk = k.replace("._checkpoint_wrapped_module.", ".").replace("_checkpoint_wrapped_module.", "")
        nk = nk.replace("._fsdp_wrapped_module.", ".").replace("_fsdp_wrapped_module.", "")
        nk = nk.replace("module.", "", 1) if nk.startswith("module.") else nk
        cleaned[nk] = v
    return cleaned


def _prune_old_checkpoints(ckpt_root: str, keep_last_n: int) -> None:
    if keep_last_n <= 0 or not os.path.isdir(ckpt_root):
        return
    step_dirs = sorted(
        d for d in os.listdir(ckpt_root)
        if d.startswith("step_") and os.path.isdir(os.path.join(ckpt_root, d))
    )
    while len(step_dirs) > keep_last_n:
        oldest = step_dirs.pop(0)
        shutil.rmtree(os.path.join(ckpt_root, oldest), ignore_errors=True)


def save_spmd_checkpoint(
    ckpt_root: str,
    step: int,
    epoch: int,
    model,
    optimizer,
    tokens_seen: int = 0,
    batch_in_epoch: int = 0,
    wandb_id: Optional[str] = None,
    keep_last_n: int = 2,
    use_dcp: bool = True,
    num_devices: int = 1,
) -> str:
    """Save SPMD distributed checkpoint (DCP) or single-device torch checkpoint with rotation."""
    wait_device_ops()
    os.makedirs(ckpt_root, exist_ok=True)
    step_dir_name = f"step_{step:08d}"
    step_dir = os.path.join(ckpt_root, step_dir_name)
    tmp_dir = step_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    if use_dcp:
        import torch.distributed.checkpoint as dist_cp
        import torch_xla.experimental.distributed_checkpoint as xc

        dcp_dir = os.path.join(tmp_dir, "dcp")
        os.makedirs(dcp_dir, exist_ok=True)
        dist_cp.save(
            state_dict={"model": model.state_dict(), "optimizer": optimizer.state_dict()},
            storage_writer=dist_cp.FileSystemWriter(dcp_dir),
            planner=xc.SPMDSavePlanner(),
        )
        fmt = "dcp"
    else:
        if is_tpu_master():
            import torch_xla.core.xla_model as xm
            payload = {
                "model": strip_wrapper_prefixes(xm._maybe_convert_to_cpu(model.state_dict())),
                "optimizer": xm._maybe_convert_to_cpu(optimizer.state_dict()),
            }
            torch.save(payload, os.path.join(tmp_dir, "checkpoint.pt"))
        fmt = "torch"

    if is_tpu_master():
        meta = {
            "step": int(step),
            "epoch": int(epoch),
            "batch_in_epoch": int(batch_in_epoch),
            "tokens_seen": int(tokens_seen),
            "wandb_id": wandb_id,
            "format": fmt,
            "num_devices": int(num_devices),
        }
        with open(os.path.join(tmp_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        if os.path.exists(step_dir):
            shutil.rmtree(step_dir, ignore_errors=True)
        os.replace(tmp_dir, step_dir)
        latest_tmp = os.path.join(ckpt_root, "latest.json.tmp")
        latest_path = os.path.join(ckpt_root, "latest.json")
        with open(latest_tmp, "w", encoding="utf-8") as f:
            json.dump({"latest_dir": step_dir_name, **meta}, f, indent=2)
        os.replace(latest_tmp, latest_path)
        _prune_old_checkpoints(ckpt_root, keep_last_n)

    wait_device_ops()
    return step_dir


def _prime_optimizer(optimizer) -> None:
    """Materialize lazy optimizer state tensors before in-place SPMD DCP load."""
    if optimizer is None or getattr(optimizer, "state", None):
        return
    import inspect
    import torch_xla.experimental.distributed_checkpoint as xc

    prime_fn = getattr(xc, "prime_optimizer", None)
    if prime_fn is not None:
        try:
            n_req = sum(
                1
                for p in inspect.signature(prime_fn).parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
        except (TypeError, ValueError):
            n_req = 1
        if n_req == 1:
            prime_fn(optimizer)
            optimizer.zero_grad(set_to_none=True)
            xla_sync()
            return

    for group in optimizer.param_groups:
        for p in group["params"]:
            if getattr(p, "requires_grad", False) and p.grad is None:
                p.grad = torch.zeros_like(p)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    xla_sync()


def load_spmd_checkpoint(ckpt_root: str, model, optimizer, use_dcp: bool = True) -> Tuple[int, int, int, int, Optional[str]]:
    """Restore latest SPMD/torch checkpoint if present. Returns (epoch, step, batch_in_epoch, tokens_seen, wandb_id)."""
    latest_path = os.path.join(ckpt_root, "latest.json")
    if not os.path.exists(latest_path):
        return 0, 0, 0, 0, None

    with open(latest_path, "r", encoding="utf-8") as f:
        latest = json.load(f)
    step_dir = os.path.join(ckpt_root, latest["latest_dir"])
    fmt = latest.get("format", "dcp" if use_dcp else "torch")

    if fmt == "dcp":
        import torch.distributed.checkpoint as dist_cp
        import torch_xla.experimental.distributed_checkpoint as xc

        dcp_dir = os.path.join(step_dir, "dcp")
        meta = dist_cp.FileSystemReader(dcp_dir).read_metadata()
        has_saved_optim = optimizer is not None and any(
            k == "optimizer" or k.startswith("optimizer.") for k in meta.state_dict_metadata
        )
        if has_saved_optim:
            _prime_optimizer(optimizer)
            state_dict = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
        else:
            state_dict = {"model": model.state_dict()}

        dist_cp.load(
            state_dict=state_dict,
            storage_reader=dist_cp.FileSystemReader(dcp_dir),
            planner=xc.SPMDLoadPlanner(),
        )
        model.load_state_dict(state_dict["model"])
        if has_saved_optim:
            optimizer.load_state_dict(state_dict["optimizer"])
    else:
        ckpt = torch.load(os.path.join(step_dir, "checkpoint.pt"), map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])

    wait_device_ops()
    return (
        int(latest.get("epoch", 0)),
        int(latest.get("step", 0)),
        int(latest.get("batch_in_epoch", 0)),
        int(latest.get("tokens_seen", 0)),
        latest.get("wandb_id"),
    )


def export_dcp_to_pth(step_dir: str, out_pth_path: str, dtype: torch.dtype = torch.bfloat16) -> str:
    """Consolidate an SPMD DCP (or torch) checkpoint into a single MiniMind .pth file on CPU."""
    os.makedirs(os.path.dirname(os.path.abspath(out_pth_path)), exist_ok=True)
    dcp_dir = os.path.join(step_dir, "dcp")
    if os.path.isdir(dcp_dir):
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        tmp_raw = out_pth_path + ".raw.tmp"
        dcp_to_torch_save(dcp_dir, tmp_raw)
        loaded = torch.load(tmp_raw, map_location="cpu")
        raw_model = loaded.get("model", loaded)
        cleaned = {k: v.to(dtype).cpu() for k, v in strip_wrapper_prefixes(raw_model).items()}
        if os.path.exists(tmp_raw):
            os.remove(tmp_raw)
    else:
        loaded = torch.load(os.path.join(step_dir, "checkpoint.pt"), map_location="cpu")
        raw_model = loaded.get("model", loaded)
        cleaned = {k: v.to(dtype).cpu() for k, v in strip_wrapper_prefixes(raw_model).items()}

    tmp_out = out_pth_path + ".tmp"
    torch.save(cleaned, tmp_out)
    os.replace(tmp_out, out_pth_path)
    return out_pth_path


class SessionBudgetGuard:
    """Tracks wall-clock runtime so Kaggle's 9-hour session terminates cleanly after saving."""

    def __init__(self, max_runtime_minutes: float = 0.0):
        self.start_time = time.monotonic()
        self.max_seconds = float(max_runtime_minutes) * 60.0 if max_runtime_minutes and max_runtime_minutes > 0 else 0.0

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    def should_stop(self) -> bool:
        return self.max_seconds > 0 and self.elapsed_seconds() >= self.max_seconds
