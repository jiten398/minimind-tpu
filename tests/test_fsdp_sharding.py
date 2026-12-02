import ast
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sharding_test_env():
    """Compile `_mark_sharding_inplace`, `_fsdp_shard_output`, `shard_batch` with stub torch/torch_xla."""
    src = (REPO_ROOT / "trainer" / "tpu_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    target_names = {"_mark_sharding_inplace", "_fsdp_shard_output", "shard_batch"}
    nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in target_names
    ]
    assert len(nodes) == 3

    calls = []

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

    def mark_sharding(t, mesh, spec):
        if type(t).__name__ == "XLAShardedTensor":
            _ = t.global_tensor  # Mirror xla_sharding.unwrap_sharded_tensor check
        calls.append((t, mesh, spec))
        return FakeXLAShardedTensor(t, with_global=True)

    spmd_mod = types.ModuleType("torch_xla.distributed.spmd")
    spmd_mod.mark_sharding = mark_sharding
    dist_mod = types.ModuleType("torch_xla.distributed")
    dist_mod.spmd = spmd_mod
    xla_mod = types.ModuleType("torch_xla")
    xla_mod.distributed = dist_mod

    ns = {"torch": FakeTorchModule("torch")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<tpu_sharding>", "exec"), ns)
    stub_modules = {
        "torch_xla": xla_mod,
        "torch_xla.distributed": dist_mod,
        "torch_xla.distributed.spmd": spmd_mod,
    }
    return ns, calls, stub_modules, FakeTensor, FakeXLAShardedTensor


class TestFSDPShardingHelpers(unittest.TestCase):
    def test_wrap_model_fsdp_v2_passes_custom_shard_output(self):
        src = (REPO_ROOT / "trainer" / "tpu_utils.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        wrap_fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wrap_model_fsdp_v2"
        )
        wrap_src = ast.get_source_segment(src, wrap_fn)
        self.assertIn("shard_output=_fsdp_shard_output", wrap_src)
        self.assertIn('kw.setdefault("shard_output", _fsdp_shard_output)', wrap_src)

    def test_shard_batch_marks_inplace_and_returns_plain_tensors(self):
        ns, calls, stub_modules, FakeTensor, FakeXLAShardedTensor = _make_sharding_test_env()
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
        self.assertEqual(calls[1][2], ("fsdp", None))
        self.assertEqual(calls[2][2], ("fsdp", None))

    def test_fsdp_shard_output_handles_causal_lm_tuple_and_broken_wrapper(self):
        ns, calls, stub_modules, FakeTensor, FakeXLAShardedTensor = _make_sharding_test_env()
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
