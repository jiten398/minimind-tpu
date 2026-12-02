import ast
from pathlib import Path
import sys
import types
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
