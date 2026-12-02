import ast
import importlib.util
from pathlib import Path
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class TestAttentionConfigStaticChecks(unittest.TestCase):
    def test_minimind_model_declares_sdpa_and_separates_tpu_attn(self):
        source = (REPO_ROOT / "model" / "model_minimind.py").read_text(encoding="utf-8")
        tree = ast.parse(source)

        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertIn("MiniMindForCausalLM", classes)
        self.assertIn("MiniMindConfig", classes)
        self.assertIn("Attention", classes)

        causal_lm = classes["MiniMindForCausalLM"]
        supports_sdpa = [
            stmt
            for stmt in causal_lm.body
            if isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_supports_sdpa" for t in stmt.targets)
        ]
        self.assertTrue(supports_sdpa, "MiniMindForCausalLM must declare _supports_sdpa = True")
        self.assertIs(ast.literal_eval(supports_sdpa[0].value), True)

        config_init = next(
            node
            for node in classes["MiniMindConfig"].body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        config_init_src = ast.get_source_segment(source, config_init)
        self.assertIn('kwargs.pop("attn_implementation", None)', config_init_src)
        self.assertIn("self.tpu_attn_implementation = resolved_tpu_attn", config_init_src)
        self.assertNotIn("self.attn_implementation =", config_init_src)

        attn_init = next(
            node
            for node in classes["Attention"].body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        attn_init_src = ast.get_source_segment(source, attn_init)
        self.assertIn("normalize_attention_config(config)", attn_init_src)

    def test_trainer_files_use_tpu_attn_implementation_and_normalize(self):
        trainer_utils_src = (REPO_ROOT / "trainer" / "trainer_utils.py").read_text(encoding="utf-8")
        self.assertIn('"tpu_attn_implementation"', trainer_utils_src)

        tpu_utils_src = (REPO_ROOT / "trainer" / "tpu_utils.py").read_text(encoding="utf-8")
        self.assertIn('getattr(config, "tpu_attn_implementation", None)', tpu_utils_src)
        self.assertIn("normalize_attention_config(model.config, attn_impl)", tpu_utils_src)

        train_tpu_src = (REPO_ROOT / "trainer" / "train_tpu.py").read_text(encoding="utf-8")
        self.assertIn("normalize_attention_config(lm_config, attn_impl)", train_tpu_src)

    def test_normalize_attention_config_behavior_with_hf_stub(self):
        """Exercise the exact normalize_attention_config function from model_minimind without importing torch."""
        source = (REPO_ROOT / "model" / "model_minimind.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        kept_nodes = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in ("_VALID_MM_ATTN_IMPLS", "_VALID_HF_ATTN_IMPLS")
                for t in node.targets
            ):
                kept_nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name == "normalize_attention_config":
                kept_nodes.append(node)
        self.assertEqual(len(kept_nodes), 3)

        mod_ns = {}
        exec(compile(ast.Module(body=kept_nodes, type_ignores=[]), "<normalize_attn>", "exec"), mod_ns)
        normalize_fn = mod_ns["normalize_attention_config"]

        class StubHFConfig:
            def __init__(self, flash_attn=True, tpu_attn_implementation="auto", hf_attn="sdpa"):
                self.flash_attn = flash_attn
                self.tpu_attn_implementation = tpu_attn_implementation
                self._attn_implementation_internal = hf_attn

            @property
            def _attn_implementation(self):
                return self._attn_implementation_internal

            @_attn_implementation.setter
            def _attn_implementation(self, value):
                self._attn_implementation_internal = value

        # 1. Default auto stays auto on MiniMind and sdpa on HF.
        cfg = StubHFConfig()
        self.assertEqual(normalize_fn(cfg), "auto")
        self.assertEqual(cfg.tpu_attn_implementation, "auto")
        self.assertEqual(cfg._attn_implementation, "sdpa")

        # 2. Pallas FlashAttention probe update leaves HF as sdpa, never "pallas_flash".
        self.assertEqual(normalize_fn(cfg, "pallas_flash"), "pallas_flash")
        self.assertEqual(cfg.tpu_attn_implementation, "pallas_flash")
        self.assertEqual(cfg._attn_implementation, "sdpa")

        # 3. Explicit HF eager override (e.g. from_pretrained(..., attn_implementation="eager")) wins.
        cfg._attn_implementation = "eager"
        self.assertEqual(normalize_fn(cfg), "eager")
        self.assertEqual(cfg.tpu_attn_implementation, "eager")
        self.assertEqual(cfg._attn_implementation, "eager")

        # 4. Legacy caller setting config.attn_implementation = "auto" / "pallas_flash" is sanitized.
        legacy_cfg = StubHFConfig(hf_attn="auto")
        legacy_cfg.attn_implementation = "pallas_flash"
        self.assertEqual(normalize_fn(legacy_cfg), "pallas_flash")
        self.assertEqual(legacy_cfg.tpu_attn_implementation, "pallas_flash")
        self.assertEqual(legacy_cfg._attn_implementation, "sdpa")
        self.assertNotIn("attn_implementation", legacy_cfg.__dict__)


@unittest.skipUnless(_HAS_TORCH and _HAS_TRANSFORMERS, "torch and transformers required for runtime model check")
class TestAttentionConfigRuntimeChecks(unittest.TestCase):
    def test_minimind_causal_lm_accepts_all_attn_modes(self):
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        from trainer.trainer_utils import build_config_from_args

        for mode in ("auto", "pallas_flash", "sdpa", "eager"):
            cfg = MiniMindConfig(
                hidden_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=128,
                attn_implementation=mode,
            )
            model = MiniMindForCausalLM(cfg)
            self.assertEqual(model.model.layers[0].self_attn.attn_impl, mode)
            expected_hf = "eager" if mode == "eager" else "sdpa"
            self.assertEqual(model.config._attn_implementation, expected_hf)

        # CLI args preset + default auto path must instantiate cleanly without PreTrainedModel ValueError.
        args = types.SimpleNamespace(
            preset="64m",
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=1,
            max_seq_len=128,
            use_moe=0,
            attn_implementation="auto",
        )
        cli_cfg = build_config_from_args(args)
        cli_model = MiniMindForCausalLM(cli_cfg)
        self.assertEqual(cli_model.config.tpu_attn_implementation, "auto")
        self.assertEqual(cli_model.config._attn_implementation, "sdpa")
