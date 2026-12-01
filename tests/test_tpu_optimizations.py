"""Tests for TPU optimizations, sequence packing, memmap I/O, and model/trainer safety."""

import ast
import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np
import pytest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dataset.packing_utils import PackedMemmapWriter, load_packed_memmap_meta, pack_token_stream

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestSequencePacking(unittest.TestCase):
    def test_static_shapes_positions_segments_and_boundary_labels(self):
        docs = [
            ([1, 10, 11, 12, 2], [1, 10, 11, 12, 2]),
            ([1, 20, 21, 2], [1, 20, 21, 2]),
            ([1, 30, 31, 32, 33, 2], [1, 30, 31, 32, 33, 2]),
        ]
        blocks = list(pack_token_stream(docs, seq_len=16, pad_token_id=0, vocab_size=6400))
        self.assertEqual(len(blocks), 1)
        ids, lbls, pos, seg, real_tokens = blocks[0]

        self.assertEqual(ids.shape, (16,))
        self.assertEqual(lbls.shape, (16,))
        self.assertEqual(pos.shape, (16,))
        self.assertEqual(seg.shape, (16,))
        self.assertEqual(real_tokens, 15)

        # Total tokens = 5 + 4 + 6 = 15, trailing 1 token is pad (segment=0, label=-100)
        self.assertEqual(ids.tolist(), [1, 10, 11, 12, 2, 1, 20, 21, 2, 1, 30, 31, 32, 33, 2, 0])
        self.assertEqual(pos.tolist(), [0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0])
        self.assertEqual(seg.tolist(), [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 0])
        # First token of every packed doc and trailing pad must be masked to -100.
        self.assertEqual(lbls.tolist(), [-100, 10, 11, 12, 2, -100, 20, 21, 2, -100, 30, 31, 32, 33, 2, -100])

    def test_long_document_splitting_and_short_skip(self):
        docs = [
            ([1], [1]),  # Too short (<2), skipped
            (list(range(10, 30)), list(range(10, 30))),  # 20 tokens > seq_len=8
        ]
        blocks = list(pack_token_stream(docs, seq_len=8, pad_token_id=0, vocab_size=6400))
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0][0].tolist(), list(range(10, 18)))
        self.assertEqual(blocks[0][2].tolist(), list(range(0, 8)))
        self.assertEqual(blocks[0][1][0], -100)
        self.assertEqual(blocks[1][0].tolist(), list(range(18, 26)))
        self.assertEqual(blocks[1][2].tolist(), list(range(8, 16)))
        self.assertEqual(blocks[1][1][0], -100)
        self.assertEqual(blocks[2][0][:4].tolist(), list(range(26, 30)))
        self.assertEqual(blocks[2][3].tolist(), [1, 1, 1, 1, 0, 0, 0, 0])

    def test_best_fit_binning_packs_multiple_docs_tightly(self):
        docs = [
            ([1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7]),       # len 7
            ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]),             # len 6
            ([10, 11, 12], [10, 11, 12]),                         # len 3 -> fits bin 0 (rem=3)
            ([20, 21, 22, 23], [20, 21, 22, 23]),                 # len 4 -> fits bin 1 (rem=4)
        ]
        blocks = list(pack_token_stream(docs, seq_len=10, pad_token_id=0, vocab_size=6400, max_open_bins=4))
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0][4], 10)
        self.assertEqual(blocks[1][4], 10)

    def test_memmap_roundtrip(self):
        docs = [
            ([1, 100, 101, 2], [-100, 100, 101, 2]),
            ([1, 200, 201, 202, 2], [-100, -100, 201, 202, 2]),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = PackedMemmapWriter(tmpdir, seq_len=8, vocab_size=6400, pad_token_id=0, stage="sft")
            written = []
            for ids, lbls, pos, seg, real_toks in pack_token_stream(docs, seq_len=8, pad_token_id=0, vocab_size=6400):
                writer.write_block(ids, lbls, pos, seg, real_toks)
                written.append((ids, lbls, pos, seg))
            meta = writer.finalize()

            self.assertEqual(meta["num_blocks"], len(written))
            self.assertEqual(meta["dtypes"]["input_ids"], "uint16")
            self.assertEqual(meta["dtypes"]["labels"], "int16")
            loaded_meta = load_packed_memmap_meta(tmpdir)
            self.assertEqual(loaded_meta["packing_efficiency"], meta["packing_efficiency"])

            shape = (loaded_meta["num_blocks"], loaded_meta["seq_len"])
            arr_ids = np.memmap(os.path.join(tmpdir, "input_ids.bin"), dtype=loaded_meta["dtypes"]["input_ids"], mode="r", shape=shape)
            arr_lbls = np.memmap(os.path.join(tmpdir, "labels.bin"), dtype=loaded_meta["dtypes"]["labels"], mode="r", shape=shape)
            np.testing.assert_array_equal(arr_ids[0], written[0][0])
            np.testing.assert_array_equal(arr_lbls[0], written[0][1])
            del arr_ids, arr_lbls

    def test_real_minimind_tokenizer_pack_end_to_end(self):
        from tokenizers import Tokenizer

        tok_path = os.path.join(ROOT_DIR, "model", "tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        texts = [
            "MiniMind is a lightweight language model trained from scratch.",
            "大语言模型通过注意力机制建模上下文关系，在TPU上使用序列打包可以大幅提升吞吐率。",
            "Kaggle TPU v5e-8 provides 128 GiB HBM and 1576 TFLOPS BF16.",
        ]
        bos_id = tok.token_to_id("<|im_start|>")
        eos_id = tok.token_to_id("<|im_end|>")
        pad_id = tok.token_to_id("<|endoftext|>")
        self.assertIsNotNone(bos_id)
        self.assertIsNotNone(eos_id)
        self.assertIsNotNone(pad_id)

        docs = []
        for t in texts:
            ids = [bos_id] + tok.encode(t).ids + [eos_id]
            docs.append((ids, list(ids)))

        blocks = list(pack_token_stream(docs, seq_len=128, pad_token_id=pad_id, vocab_size=tok.get_vocab_size()))
        self.assertEqual(len(blocks), 1)
        ids, lbls, pos, seg, real_toks = blocks[0]
        self.assertEqual(ids.shape, (128,))
        self.assertGreater(real_toks, 20)
        self.assertEqual(seg[:real_toks].max(), 3)
        self.assertTrue((seg[real_toks:] == 0).all())
        self.assertTrue((lbls[real_toks:] == -100).all())


class TestModelAndTrainerStaticChecks(unittest.TestCase):
    def test_1b_tpu_preset_128_alignment_and_param_count(self):
        model_path = os.path.join(ROOT_DIR, "model", "model_minimind.py")
        with open(model_path, "r", encoding="utf-8") as f:
            source = f.read()

        # Verify no host-syncing torch.all(attention_mask == 1) remains in model_minimind.py.
        self.assertNotIn("torch.all(attention_mask", source)
        self.assertIn('device.type != "xla"', source)

        tree = ast.parse(source)
        presets_node = next(
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "MODEL_PRESETS" for t in node.targets)
        )
        presets = ast.literal_eval(presets_node)
        cfg = presets["1b-tpu"]
        self.assertEqual(cfg["hidden_size"] % 128, 0)
        self.assertEqual(cfg["head_dim"] % 128, 0)
        self.assertEqual(cfg["intermediate_size"] % 128, 0)

        h = cfg["hidden_size"]
        l = cfg["num_hidden_layers"]
        q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
        kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]
        inter = cfg["intermediate_size"]
        vocab = 6400
        per_layer = (h * q_dim + 2 * h * kv_dim + q_dim * h) + 2 * cfg["head_dim"] + 2 * h + (3 * h * inter)
        total_params = l * per_layer + vocab * h + h
        self.assertGreater(total_params, 950_000_000)
        self.assertLess(total_params, 1_100_000_000)

    def test_all_python_files_parse_cleanly(self):
        for dirpath, _, filenames in os.walk(ROOT_DIR):
            if ".git" in dirpath:
                continue
            for name in filenames:
                if name.endswith(".py"):
                    full_path = os.path.join(dirpath, name)
                    with open(full_path, "r", encoding="utf-8") as f:
                        ast.parse(f.read(), filename=full_path)

    def test_train_tpu_supports_dpo_and_instruct_export(self):
        with open(os.path.join(ROOT_DIR, "trainer", "train_tpu.py"), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        defaults_node = next(
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "STAGE_DEFAULTS" for t in node.targets)
        )
        defaults = ast.literal_eval(defaults_node)
        self.assertEqual(set(defaults.keys()), {"pretrain", "sft", "dpo"})
        self.assertEqual(defaults["dpo"]["from_weight"], "full_sft")
        self.assertLess(defaults["dpo"]["lr"], defaults["sft"]["lr"])

    def test_push_to_hf_bundle_validation(self):
        from scripts.push_to_hf import validate_hf_bundle

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                validate_hf_bundle(tmpdir)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                with open(os.path.join(tmpdir, name), "w", encoding="utf-8") as f:
                    f.write("{}")
            with self.assertRaises(FileNotFoundError):
                validate_hf_bundle(tmpdir)
            with open(os.path.join(tmpdir, "model.safetensors"), "wb") as f:
                f.write(b"0")
            validate_hf_bundle(tmpdir)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local Windows environment")
class TestTorchRuntimeChecks(unittest.TestCase):
    def test_model_forward_with_packed_position_and_segment_ids(self):
        import torch
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        from dataset.lm_dataset import MemmapPackedDataset

        cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
        model = MiniMindForCausalLM(cfg)
        input_ids = torch.randint(0, 128, (2, 16))
        position_ids = torch.tensor([list(range(8)) * 2, list(range(16))], dtype=torch.int32)
        segment_ids = torch.tensor([[1] * 8 + [2] * 8, [1] * 12 + [0] * 4], dtype=torch.int32)
        labels = input_ids.clone()
        out = model(input_ids, position_ids=position_ids, segment_ids=segment_ids, labels=labels)
        self.assertIsNotNone(out.loss)
        out.loss.backward()

        # Verify static MoE path matches sparse MoE path outputs.
        moe_cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=128, use_moe=True, static_moe=False)
        moe_model = MiniMindForCausalLM(moe_cfg).eval()
        with torch.no_grad():
            sparse_logits = moe_model(input_ids, position_ids=position_ids, segment_ids=segment_ids).logits
            moe_model.config.static_moe = True
            static_logits = moe_model(input_ids, position_ids=position_ids, segment_ids=segment_ids).logits
        self.assertTrue(torch.allclose(sparse_logits, static_logits, atol=1e-5))

        # Verify MemmapPackedDataset __getitem__
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = PackedMemmapWriter(tmpdir, seq_len=16, vocab_size=128, pad_token_id=0)
            for _ in range(3):
                writer.write_block(input_ids[0].numpy(), labels[0].numpy(), position_ids[0].numpy(), segment_ids[0].numpy(), 16)
            writer.finalize()
            ds = MemmapPackedDataset(tmpdir)
            self.assertEqual(len(ds), 3)
            b_ids, b_lbls, b_pos, b_seg = ds[0]
            self.assertEqual(b_ids.shape, (16,))
            self.assertEqual(b_pos.dtype, torch.int32)
            self.assertEqual(b_seg.dtype, torch.int32)
            del ds

    def test_tpu_utils_helpers(self):
        from trainer.tpu_utils import SessionBudgetGuard, strip_wrapper_prefixes

        sd = {
            "model.layers.0._checkpoint_wrapped_module.self_attn.q_proj.weight": 1,
            "_fsdp_wrapped_module.lm_head.weight": 2,
        }
        cleaned = strip_wrapper_prefixes(sd)
        self.assertIn("model.layers.0.self_attn.q_proj.weight", cleaned)
        self.assertIn("lm_head.weight", cleaned)
        guard = SessionBudgetGuard(max_runtime_minutes=0)
        self.assertFalse(guard.should_stop())

    def test_dpo_pair_tensors_and_instruct_artifacts(self):
        import json
        from transformers import AutoTokenizer
        from model.model_minimind import MiniMindConfig
        from dataset.lm_dataset import build_dpo_pair_tensors
        from scripts.convert_model import write_instruct_artifacts

        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT_DIR, "model"))
        bos_id = tok(f"{tok.bos_token}assistant\n", add_special_tokens=False).input_ids
        eos_id = tok(f"{tok.eos_token}\n", add_special_tokens=False).input_ids
        chosen = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
        rejected = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "5"}]
        pair = build_dpo_pair_tensors(chosen, rejected, tok, bos_id, eos_id, seq_len=64)
        self.assertEqual(pair["x_chosen"].shape, (64,))
        self.assertEqual(pair["mask_rejected"].shape, (64,))
        self.assertGreater(int(pair["mask_chosen"].sum()), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = MiniMindConfig(hidden_size=128, num_hidden_layers=2, vocab_size=len(tok))
            write_instruct_artifacts(tmpdir, cfg, param_count=1_000_000, model_name="minimind-tpu-instruct")
            with open(os.path.join(tmpdir, "generation_config.json"), "r", encoding="utf-8") as f:
                gen = json.load(f)
            self.assertEqual(gen["eos_token_id"], cfg.eos_token_id)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "README.md")))
