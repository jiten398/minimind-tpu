import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from typing import Optional, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sharding_test_env(pre_sharded_spec=""):
    """Compile `_mark_sharding_inplace`, `_fsdp_shard_output`, `shard_batch`, `xla_sync`, and `wrap_dataloader_spmd`."""
    src = (REPO_ROOT / "trainer" / "tpu_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target_names = {
        "_mark_sharding_inplace",
        "_fsdp_shard_output",
        "shard_batch",
        "xla_sync",
        "wrap_dataloader_spmd",
    }
    nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in target_names
    ]
    assert len(nodes) == len(target_names)

    calls = []
    loader_calls = []

    class FakeTensor:
        def __init__(self, ndim=2, name="t"):
            self.ndim = ndim
            self.name = name

    class FakeXLAShardedTensor(FakeTensor):
        def __init__(self, base, with_global=True):
            super().__init__(ndim=base.ndim, name=base.name)
            if with_global:
                self.global_tensor = base

    FakeXLAShardedTensor.__name__ = "XLAShardedTensor"

    class FakeTorchModule(types.ModuleType):
        @staticmethod
        def is_tensor(obj):
            return isinstance(obj, FakeTensor)

    class FakeShardingSpec:
        def __init__(self, mesh, partition_spec):
            self.mesh = mesh
            self.partition_spec = partition_spec

    def mark_sharding(t, mesh, spec):
        if type(t).__name__ == "XLAShardedTensor":
            _ = t.global_tensor
        calls.append((t, mesh, spec))
        return FakeXLAShardedTensor(t, with_global=True)

    spmd_mod = types.ModuleType("torch_xla.distributed.spmd")
    spmd_mod.mark_sharding = mark_sharding
    spmd_mod.ShardingSpec = FakeShardingSpec

    pl_mod = types.ModuleType("torch_xla.distributed.parallel_loader")

    def fake_mp_device_loader(loader, device, input_sharding=None):
        loader_calls.append((loader, device, input_sharding))
        return ("mp_loader", loader, device, input_sharding)

    pl_mod.MpDeviceLoader = fake_mp_device_loader

    dist_mod = types.ModuleType("torch_xla.distributed")
    dist_mod.spmd = spmd_mod
    dist_mod.parallel_loader = pl_mod

    xm_calls = []
    xm_mod = types.ModuleType("torch_xla.core.xla_model")
    xm_mod.mark_step = lambda: xm_calls.append("mark_step")
    core_mod = types.ModuleType("torch_xla.core")
    core_mod.xla_model = xm_mod

    xlac_mod = types.SimpleNamespace(_get_xla_sharding_spec=lambda _t: pre_sharded_spec)

    xla_mod = types.ModuleType("torch_xla")
    xla_mod.distributed = dist_mod
    xla_mod.core = core_mod
    xla_mod._XLAC = xlac_mod
    xla_mod.sync = lambda: xm_calls.append("sync")

    ns = {"torch": FakeTorchModule("torch")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<tpu_sharding>", "exec"), ns)
    stub_modules = {
        "torch_xla": xla_mod,
        "torch_xla.core": core_mod,
        "torch_xla.core.xla_model": xm_mod,
        "torch_xla.distributed": dist_mod,
        "torch_xla.distributed.spmd": spmd_mod,
        "torch_xla.distributed.parallel_loader": pl_mod,
    }
    return ns, calls, loader_calls, xla_mod, xm_calls, stub_modules, FakeTensor, FakeXLAShardedTensor


class TestFSDPShardingHelpers(unittest.TestCase):
    def test_wrap_model_fsdp_v2_passes_custom_shard_output_ckpt_and_sync(self):
        src = (REPO_ROOT / "trainer" / "tpu_utils.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        wrap_fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wrap_model_fsdp_v2"
        )
        wrap_src = ast.get_source_segment(src, wrap_fn)
        self.assertIn("shard_output=_fsdp_shard_output", wrap_src)
        self.assertIn('kw.setdefault("shard_output", _fsdp_shard_output)', wrap_src)
        self.assertIn('attn_impl != "pallas_flash"', wrap_src)
        self.assertIn("xla_sync()", wrap_src)
        self.assertLess(wrap_src.index("model.to(device)"), wrap_src.index("model.tie_weights()"))

        # Ensure MiniMindModel calls layer positionally (no kwargs) with separated cos/sin tensors.
        mm_src = (REPO_ROOT / "model" / "model_minimind.py").read_text(encoding="utf-8")
        mm_tree = ast.parse(mm_src)
        mm_cls = next(n for n in mm_tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniMindModel")
        mm_fwd = next(n for n in mm_cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        for node in ast.walk(mm_fwd):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "layer":
                self.assertEqual(node.keywords, [])
                self.assertEqual(len(node.args), 7)

    def test_xla_sync_propagates_runtime_error_without_double_sync(self):
        ns, _calls, _lc, xla_mod, xm_calls, stub_modules, _FT, _FXT = _make_sharding_test_env()
        xla_sync = ns["xla_sync"]

        def broken_sync():
            xm_calls.append("sync_raise")
            raise RuntimeError("boom during first sync")

        xla_mod.sync = broken_sync
        with mock.patch.dict(sys.modules, stub_modules):
            with self.assertRaisesRegex(RuntimeError, "boom during first sync"):
                xla_sync()
        self.assertEqual(xm_calls, ["sync_raise"])

    def test_wrap_dataloader_spmd_uses_input_sharding_when_multichip(self):
        ns, _calls, loader_calls, _xm, _xc, stub_modules, _FT, _FXT = _make_sharding_test_env()
        wrap_dl = ns["wrap_dataloader_spmd"]
        mesh = object()

        with mock.patch.dict(sys.modules, stub_modules):
            wrap_dl("cpu_loader", "xla:0", mesh=mesh, num_devices=8)
            wrap_dl("cpu_loader_1", "xla:0", mesh=mesh, num_devices=1)

        self.assertEqual(len(loader_calls), 2)
        self.assertIsNotNone(loader_calls[0][2])
        self.assertIs(loader_calls[0][2].mesh, mesh)
        self.assertEqual(loader_calls[0][2].partition_spec, ("fsdp", None))
        self.assertIsNone(loader_calls[1][2])

    def test_shard_batch_marks_inplace_and_skips_pre_sharded_tensors(self):
        ns, calls, _lc, _xm, _xc, stub_modules, FakeTensor, FakeXLAShardedTensor = _make_sharding_test_env()
        shard_batch = ns["shard_batch"]

        t1 = FakeTensor(ndim=2, name="input_ids")
        t2 = FakeTensor(ndim=2, name="labels")
        t3 = FakeTensor(ndim=1, name="scalar_vec")
        mesh = object()

        with mock.patch.dict(sys.modules, stub_modules):
            out = shard_batch((t1, t2, t3), mesh, num_devices=8)
            dict_out = shard_batch({"x": t1, "s": t3}, mesh, num_devices=8)

        self.assertIs(out[0], t1)
        self.assertIs(out[1], t2)
        self.assertIs(out[2], t3)
        self.assertIs(dict_out["x"], t1)
        self.assertIs(dict_out["s"], t3)
        self.assertIsNot(type(out[0]), FakeXLAShardedTensor)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][2], ("fsdp", None))

        # Pre-sharded tensor (from MpDeviceLoader input_sharding) should not be redundantly re-marked.
        ns2, calls2, _lc2, _xm2, _xc2, stub_modules2, FT2, _FXT2 = _make_sharding_test_env(
            pre_sharded_spec="{devices=[8,1]<=[8]}"
        )
        with mock.patch.dict(sys.modules, stub_modules2):
            out2 = ns2["shard_batch"]((FT2(2), FT2(2)), mesh, num_devices=8)
        self.assertEqual(len(out2), 2)
        self.assertEqual(calls2, [])

    def test_fsdp_shard_output_handles_causal_lm_tuple_and_broken_wrapper(self):
        ns, calls, _lc, _xm, _xc, stub_modules, FakeTensor, FakeXLAShardedTensor = _make_sharding_test_env()
        shard_output = ns["_fsdp_shard_output"]
        mesh = object()

        with mock.patch.dict(sys.modules, stub_modules):
            # 1. Outer MiniMindForCausalLM ModelOutput with .logits [B, S, V]
            logits = FakeTensor(ndim=3, name="logits")
            causal_out = types.SimpleNamespace(loss=FakeTensor(ndim=1), logits=logits)
            shard_output(causal_out, mesh)

            # 2. Inner MiniMindBlock tuple output (hidden_states, None)
            hidden = FakeTensor(ndim=3, name="hidden_states")
            shard_output((hidden, None), mesh)

            # 3. Defensive skip when an XLAShardedTensor subclass lacks `.global_tensor`
            broken = FakeXLAShardedTensor(FakeTensor(ndim=3, name="broken"), with_global=False)
            shard_output((broken, None), mesh)

        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0][0], logits)
        self.assertEqual(calls[0][2], ("fsdp", None, None))
        self.assertIs(calls[1][0], hidden)
        self.assertEqual(calls[1][2], ("fsdp", None, None))


def _make_checkpoint_test_env(metadata_keys, with_prime_fn=True):
    """Compile `_prime_optimizer` and `load_spmd_checkpoint` with stubbed DCP/XLA modules."""
    src = (REPO_ROOT / "trainer" / "tpu_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target_names = {"xla_sync", "wait_device_ops", "_prime_optimizer", "load_spmd_checkpoint"}
    nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in target_names
    ]
    assert len(nodes) == len(target_names)

    events = []

    class FakeParam:
        def __init__(self, requires_grad=True):
            self.requires_grad = requires_grad
            self.grad = None

    class FakeModel:
        def __init__(self):
            self.loaded = None

        def state_dict(self):
            return {"w": "model_tensor"}

        def load_state_dict(self, sd):
            events.append(("model_load_state_dict", dict(sd)))
            self.loaded = sd

    class FakeOptimizer:
        def __init__(self):
            self.param_groups = [{"params": [FakeParam()]}]
            self.state = {}
            self.loaded = None

        def state_dict(self):
            return {"state": dict(self.state), "param_groups": list(self.param_groups)}

        def step(self):
            events.append(("optimizer_step",))
            for idx, p in enumerate(self.param_groups[0]["params"]):
                self.state[idx] = {"step": "1", "exp_avg": f"zero_{id(p)}"}

        def zero_grad(self, set_to_none=False):
            events.append(("zero_grad", set_to_none))
            for p in self.param_groups[0]["params"]:
                p.grad = None if set_to_none else "zero_grad"

        def load_state_dict(self, sd):
            events.append(("optimizer_load_state_dict", sd))
            self.loaded = sd

    class FakeReader:
        def __init__(self, path):
            self.path = path

        def read_metadata(self):
            events.append(("read_metadata", self.path))
            return types.SimpleNamespace(state_dict_metadata={k: object() for k in metadata_keys})

    def fake_dcp_load(state_dict, storage_reader, planner):
        events.append(("dcp_load", set(state_dict.keys()), bool(state_dict.get("optimizer", {}).get("state"))))
        if "optimizer" in state_dict and not state_dict["optimizer"]["state"]:
            raise RuntimeError("Missing key in checkpoint state_dict: optimizer.")
        state_dict["model"]["w"] = "restored_weight"
        if "optimizer" in state_dict:
            state_dict["optimizer"]["state"][0] = {"step": "3500", "exp_avg": "restored_exp_avg"}

    def fake_prime(optimizer):
        events.append(("xc_prime_optimizer",))
        optimizer.step()

    dcp_mod = types.ModuleType("torch.distributed.checkpoint")
    dcp_mod.FileSystemReader = FakeReader
    dcp_mod.load = fake_dcp_load
    torch_dist_mod = types.ModuleType("torch.distributed")
    torch_dist_mod.checkpoint = dcp_mod

    xc_mod = types.ModuleType("torch_xla.experimental.distributed_checkpoint")
    xc_mod.SPMDLoadPlanner = lambda: "spmd_load_planner"
    if with_prime_fn:
        xc_mod.prime_optimizer = fake_prime
    exp_mod = types.ModuleType("torch_xla.experimental")
    exp_mod.distributed_checkpoint = xc_mod

    xm_mod = types.ModuleType("torch_xla.core.xla_model")
    xm_mod.wait_device_ops = lambda: events.append(("wait_device_ops",))
    xm_mod.mark_step = lambda: events.append(("mark_step",))
    core_mod = types.ModuleType("torch_xla.core")
    core_mod.xla_model = xm_mod

    xla_mod = types.ModuleType("torch_xla")
    xla_mod.core = core_mod
    xla_mod.experimental = exp_mod
    xla_mod.sync = lambda: events.append(("xla_sync",))

    fake_torch = types.ModuleType("torch")
    fake_torch.zeros_like = lambda p: ("zeros_like", p)
    fake_torch.distributed = torch_dist_mod

    ns = {"json": json, "os": os, "Optional": Optional, "Tuple": Tuple, "torch": fake_torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<tpu_ckpt>", "exec"), ns)
    stub_modules = {
        "torch": fake_torch,
        "torch.distributed": torch_dist_mod,
        "torch.distributed.checkpoint": dcp_mod,
        "torch_xla": xla_mod,
        "torch_xla.core": core_mod,
        "torch_xla.core.xla_model": xm_mod,
        "torch_xla.experimental": exp_mod,
        "torch_xla.experimental.distributed_checkpoint": xc_mod,
    }
    return ns, events, stub_modules, FakeModel, FakeOptimizer


class TestDCPCheckpointResume(unittest.TestCase):
    def test_load_spmd_checkpoint_primes_optimizer_before_dcp_load(self):
        ns, events, stub_modules, FakeModel, FakeOptimizer = _make_checkpoint_test_env(
            metadata_keys=("model.w", "optimizer.state.0.exp_avg", "optimizer.param_groups"),
            with_prime_fn=True,
        )
        load_spmd = ns["load_spmd_checkpoint"]
        model, opt = FakeModel(), FakeOptimizer()

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "latest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "latest_dir": "step_00003500",
                        "epoch": 0,
                        "step": 3500,
                        "batch_in_epoch": 14000,
                        "tokens_seen": 917504000,
                        "format": "dcp",
                    },
                    f,
                )
            with mock.patch.dict(sys.modules, stub_modules):
                res = load_spmd(tmpdir, model, opt, use_dcp=True)

        self.assertEqual(res, (0, 3500, 14000, 917504000, None))
        self.assertEqual(model.loaded, {"w": "restored_weight"})
        self.assertEqual(opt.loaded["state"][0]["step"], "3500")
        event_names = [e[0] for e in events]
        self.assertLess(event_names.index("xc_prime_optimizer"), event_names.index("dcp_load"))
        self.assertIn(("zero_grad", True), events)
        self.assertIn(("dcp_load", {"model", "optimizer"}, True), events)

    def test_load_spmd_checkpoint_fallback_prime_and_model_only_dcp(self):
        # Fallback path when torch_xla lacks xc.prime_optimizer
        ns, events, stub_modules, FakeModel, FakeOptimizer = _make_checkpoint_test_env(
            metadata_keys=("model.w", "optimizer.state.0.exp_avg"),
            with_prime_fn=False,
        )
        model, opt = FakeModel(), FakeOptimizer()
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "latest.json"), "w", encoding="utf-8") as f:
                json.dump({"latest_dir": "step_00000500", "step": 500, "format": "dcp"}, f)
            with mock.patch.dict(sys.modules, stub_modules):
                ns["load_spmd_checkpoint"](tmpdir, model, opt, use_dcp=True)
        self.assertIn(("optimizer_step",), events)
        self.assertIn(("dcp_load", {"model", "optimizer"}, True), events)

        # Model-only DCP checkpoint should skip priming and omit "optimizer" from state_dict
        ns2, events2, stub_modules2, FakeModel2, FakeOptimizer2 = _make_checkpoint_test_env(
            metadata_keys=("model.w",),
            with_prime_fn=True,
        )
        model2, opt2 = FakeModel2(), FakeOptimizer2()
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "latest.json"), "w", encoding="utf-8") as f:
                json.dump({"latest_dir": "step_00000500", "step": 500, "format": "dcp"}, f)
            with mock.patch.dict(sys.modules, stub_modules2):
                ns2["load_spmd_checkpoint"](tmpdir, model2, opt2, use_dcp=True)
        self.assertNotIn(("xc_prime_optimizer",), events2)
        self.assertIn(("dcp_load", {"model"}, False), events2)
        self.assertIsNone(opt2.loaded)
