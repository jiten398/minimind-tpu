"""Tests for multi-format Kaggle dataset ingestion, discovery, weighted mixing, and multilingual tokenizer training."""

import csv
import json
import os
import sys
import tempfile
import unittest

from tokenizers import Tokenizer

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dataset.kaggle_sources import (
    detect_script_profile,
    is_mix_manifest,
    load_mix_manifest,
    mix_sources_weighted,
    normalize_row_to_conversations,
    normalize_row_to_dpo,
    normalize_row_to_text,
)
from dataset.packing_utils import pack_token_stream
from scripts.discover_kaggle_datasets import build_dpo_manifest, build_manifests, inspect_dataset_dir
from trainer.train_tokenizer import train_tokenizer


class TestKaggleMultiFormatSources(unittest.TestCase):
    def test_schema_normalizers_across_kaggle_formats(self):
        # 1. ShareGPT / conversational format
        sharegpt_row = {"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello!"}]}
        convs = normalize_row_to_conversations(sharegpt_row)
        self.assertEqual(convs, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}])

        # 2. SciQ / Science / Physics QA format with support + explanation
        sciq_row = {
            "question": "What force keeps planets in orbit?",
            "support": "Classical mechanics.",
            "correct_answer": "Gravity",
            "explanation": "Gravitational attraction provides centripetal acceleration.",
        }
        sft_sciq = normalize_row_to_conversations(sciq_row)
        self.assertIsNotNone(sft_sciq)
        self.assertIn("Classical mechanics.", sft_sciq[0]["content"])
        self.assertIn("Gravity", sft_sciq[1]["content"])
        self.assertIn("Gravitational attraction", sft_sciq[1]["content"])

        # 3. Pretrain text with title + body
        article_row = {"title": "Newton's Laws", "article": "Every object persists in its state of rest."}
        text = normalize_row_to_text(article_row)
        self.assertTrue(text.startswith("Newton's Laws\n\nEvery object"))

    def test_script_detection_en_hi_or_code(self):
        self.assertEqual(detect_script_profile(["न्यूटन का गति का नियम ऊर्जा और संवेग को समझाता है।"])["language"], "hi")
        self.assertEqual(detect_script_profile(["ନିଉଟନଙ୍କ ଗତିର ନିୟମ ବଳ ଓ ତ୍ୱରଣ ବିଷୟରେ ବୁଝାଏ।"])["language"], "or")
        self.assertEqual(detect_script_profile(["def solve(x):\n    import math\n    return math.sqrt(x);"])["language"], "code")
        self.assertEqual(detect_script_profile(["Thermodynamics studies heat, work, and entropy in physical systems."])["language"], "en")

    def test_discovery_weighted_mix_and_multilingual_tokenizer_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_root = os.path.join(tmpdir, "kaggle_input")
            en_dir = os.path.join(input_root, "english-chat-corpus")
            hi_dir = os.path.join(input_root, "hindi-news-corpus")
            or_dir = os.path.join(input_root, "odia-wikipedia-articles")
            code_dir = os.path.join(input_root, "python-coding-questions")
            phys_dir = os.path.join(input_root, "physics-science-gk")
            for d in (en_dir, hi_dir, or_dir, code_dir, phys_dir):
                os.makedirs(d, exist_ok=True)

            # English JSONL chat
            with open(os.path.join(en_dir, "chat.jsonl"), "w", encoding="utf-8") as f:
                for i in range(15):
                    f.write(json.dumps({"conversations": [
                        {"role": "user", "content": f"How do I explain topic {i} clearly in English?"},
                        {"role": "assistant", "content": f"Here is a clear English explanation of topic {i}."},
                    ]}) + "\n")

            # Hindi TXT corpus
            with open(os.path.join(hi_dir, "hindi.txt"), "w", encoding="utf-8") as f:
                for i in range(10):
                    f.write(f"विज्ञान और सामान्य ज्ञान के अनुसार पृथ्वी सूर्य के चारों ओर घूमती है। अनुच्छेद {i}\n\n")

            # Odia CSV corpus
            with open(os.path.join(or_dir, "odia.csv"), "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["title", "text"])
                for i in range(10):
                    w.writerow([f"ଓଡ଼ିଆ ବିଜ୍ଞାନ {i}", f"ନିଉଟନଙ୍କ ଗତିର ନିୟମ ଅନୁଯାୟୀ ବଳ ଓ ତ୍ୱରଣର ସମ୍ପର୍କ ଅତ୍ୟନ୍ତ ଗୁରୁତ୍ୱପୂର୍ଣ୍ଣ। ପାଠ {i}"])

            # Python Code CSV (SFT + Pretrain)
            with open(os.path.join(code_dir, "python.csv"), "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["instruction", "output"])
                for i in range(10):
                    w.writerow([f"Write Python function f_{i}", f"def f_{i}(x):\n    return x * {i}"])

            # Physics & GK JSON array
            with open(os.path.join(phys_dir, "physics.json"), "w", encoding="utf-8") as f:
                json.dump([
                    {"question": f"What is Newton law {i}?", "answer": f"Law {i} relates force, mass, and acceleration."}
                    for i in range(10)
                ], f)

            # 1. Auto-discover Kaggle directory
            entries = [inspect_dataset_dir(os.path.join(input_root, d)) for d in sorted(os.listdir(input_root))]
            entries = [e for e in entries if e is not None]
            self.assertEqual({e["domain"] for e in entries}, {"en", "hi", "or", "code", "science_gk"})

            pre_manifest, sft_manifest = build_manifests(entries)
            self.assertEqual(len(pre_manifest["sources"]), 5)
            self.assertEqual(len(sft_manifest["sources"]), 3)

            pre_mix_path = os.path.join(tmpdir, "pretrain_mix.json")
            with open(pre_mix_path, "w", encoding="utf-8") as f:
                json.dump(pre_manifest, f)
            self.assertTrue(is_mix_manifest(pre_mix_path))

            # 2. Verify weighted mixing yields samples from all 5 domains
            mixed = list(mix_sources_weighted(pre_manifest["sources"], target_stage="pretrain", seed=7, max_samples=120))
            seen_sources = {m["_source"] for m in mixed}
            self.assertEqual(len(seen_sources), 5)

            # 3. Train a multilingual BPE tokenizer on the mix and verify lossless encode/decode
            tok_dir = os.path.join(tmpdir, "tok_multi")
            train_tokenizer(pre_mix_path, tok_dir, vocab_size=1024, max_lines=100)
            tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
            with open(os.path.join(tok_dir, "tokenizer_config.json"), "r", encoding="utf-8") as f:
                tok_cfg = json.load(f)
            self.assertIn("chat_template", tok_cfg)
            self.assertIsNotNone(tok.token_to_id("<think>"))
            self.assertIsNotNone(tok.token_to_id("<tool_call>"))

            samples = [
                "Here is a clear English explanation.",
                "पृथ्वी सूर्य के चारों ओर घूमती है।",
                "ନିଉଟନଙ୍କ ଗତିର ନିୟମ ଅନୁଯାୟୀ ବଳ ଓ ତ୍ୱରଣର ସମ୍ପର୍କ।",
                "def f_1(x):\n    return x * 1",
            ]
            bos_id = tok.token_to_id("<|im_start|>")
            eos_id = tok.token_to_id("<|im_end|>")
            pad_id = tok.token_to_id("<|endoftext|>")
            docs = []
            for s in samples:
                enc = tok.encode(s).ids
                self.assertEqual(tok.decode(enc), s)
                docs.append(([bos_id] + enc + [eos_id], [bos_id] + enc + [eos_id]))

            # 4. Pack multilingual docs into static TPU-aligned blocks
            blocks = list(pack_token_stream(docs, seq_len=128, pad_token_id=pad_id, vocab_size=tok.get_vocab_size()))
            self.assertGreaterEqual(len(blocks), 1)
            self.assertEqual(blocks[0][0].shape, (128,))

    def test_dpo_normalizers_discovery_configs_and_notebook(self):
        # 1. Camel-AI physics SFT schema
        phys_row = {"message_1": "What is entropy?", "message_2": "A measure of disorder/microstates."}
        phys_convs = normalize_row_to_conversations(phys_row)
        self.assertEqual(phys_convs[0]["content"], "What is entropy?")
        self.assertEqual(phys_convs[1]["content"], "A measure of disorder/microstates.")

        # 2. Conversational DPO (UltraFeedback schema)
        uf_row = {
            "chosen": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Good answer"}],
            "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Bad answer"}],
        }
        uf_pair = normalize_row_to_dpo(uf_row)
        self.assertIsNotNone(uf_pair)
        self.assertEqual(uf_pair["chosen"][1]["content"], "Good answer")
        self.assertEqual(uf_pair["rejected"][1]["content"], "Bad answer")

        # 3. String DPO (Orca DPO schema)
        orca_row = {"system": "Be precise.", "question": "2+2?", "chosen": "4", "rejected": "5"}
        orca_pair = normalize_row_to_dpo(orca_row)
        self.assertIsNotNone(orca_pair)
        self.assertEqual(orca_pair["chosen"][0], {"role": "system", "content": "Be precise."})
        self.assertEqual(orca_pair["rejected"][2], {"role": "assistant", "content": "5"})

        # 4. A/B winner schema + discovery separation
        with tempfile.TemporaryDirectory() as tmpdir:
            dpo_dir = os.path.join(tmpdir, "dpo-pref-pairs")
            os.makedirs(dpo_dir, exist_ok=True)
            with open(os.path.join(dpo_dir, "prefs.jsonl"), "w", encoding="utf-8") as f:
                for i in range(6):
                    f.write(json.dumps({
                        "prompt": f"Explain {i}",
                        "response_a": f"Detailed explanation {i}",
                        "response_b": f"Vague {i}",
                        "winner": "model_a",
                    }) + "\n")

            info = inspect_dataset_dir(dpo_dir)
            self.assertIsNotNone(info)
            self.assertTrue(info["has_dpo"])
            self.assertFalse(info["has_sft"])
            dpo_manifest = build_dpo_manifest([info])
            self.assertEqual(len(dpo_manifest["sources"]), 1)

            mixed_dpo = list(mix_sources_weighted(dpo_manifest["sources"], target_stage="dpo", max_samples=5))
            self.assertEqual(len(mixed_dpo), 5)
            self.assertIn("chosen", mixed_dpo[0])
            self.assertIn("rejected", mixed_dpo[0])

        # 5. Verify instruct mix configs and Kaggle notebook parse cleanly
        for rel in ("configs/kaggle_sft_mix.json", "configs/kaggle_dpo_mix.json"):
            manifest = load_mix_manifest(os.path.join(ROOT_DIR, rel))
            self.assertGreaterEqual(len(manifest["sources"]), 2)

        nb_path = os.path.join(ROOT_DIR, "notebooks", "minimind_tpu_instruct_kaggle.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)

    def test_indu_identity_datasets_mix_resolution_and_prompts(self):
        from dataset.kaggle_sources import iter_normalized_source

        sft_id_path = os.path.join(ROOT_DIR, "dataset", "identity_indu.jsonl")
        dpo_id_path = os.path.join(ROOT_DIR, "dataset", "identity_indu_dpo.jsonl")

        sft_rows = list(iter_normalized_source({"name": "id_sft", "path": sft_id_path}, target_stage="sft"))
        self.assertGreaterEqual(len(sft_rows), 50)
        for row in sft_rows:
            assistant_text = " ".join(m["content"] for m in row["conversations"] if m["role"] == "assistant")
            self.assertIn("Indu", assistant_text)
            self.assertIn("IndusNeural", assistant_text)

        dpo_rows = list(iter_normalized_source({"name": "id_dpo", "path": dpo_id_path}, target_stage="dpo"))
        self.assertGreaterEqual(len(dpo_rows), 20)
        for row in dpo_rows:
            chosen_text = " ".join(m["content"] for m in row["chosen"] if m["role"] == "assistant")
            rejected_text = " ".join(m["content"] for m in row["rejected"] if m["role"] == "assistant")
            self.assertIn("Indu", chosen_text)
            self.assertIn("IndusNeural", chosen_text)
            self.assertNotEqual(chosen_text, rejected_text)

        # Verify load_mix_manifest resolves ../dataset/identity_indu*.jsonl cleanly regardless of CWD
        sft_manifest = load_mix_manifest(os.path.join(ROOT_DIR, "configs", "kaggle_sft_mix.json"))
        self.assertTrue(os.path.exists(sft_manifest["sources"][0]["path"]))
        dpo_manifest = load_mix_manifest(os.path.join(ROOT_DIR, "configs", "kaggle_dpo_mix.json"))
        self.assertTrue(os.path.exists(dpo_manifest["sources"][0]["path"]))

        # Verify lm_dataset SYSTEM_PROMPTS use Indu / IndusNeural instead of MiniMind
        with open(os.path.join(ROOT_DIR, "dataset", "lm_dataset.py"), "r", encoding="utf-8") as f:
            lm_src = f.read()
        self.assertIn("You are Indu, a helpful and knowledgeable AI assistant developed by IndusNeural.", lm_src)
        self.assertNotIn("You are minimind,", lm_src)

        # Verify pretrain mix uses FineWeb-2 Parquet instead of legacy IndicCorpV2 script
        pre_mix = load_mix_manifest(os.path.join(ROOT_DIR, "configs", "kaggle_multilingual_mix.json"))
        paths = [s["path"] for s in pre_mix["sources"]]
        self.assertNotIn("ai4bharat/IndicCorpV2", paths)
        self.assertIn("HuggingFaceFW/fineweb-2", paths)

    def test_repo_mount_filter_and_mix_fallback(self):
        from scripts.discover_kaggle_datasets import _is_repo_mount

        self.assertTrue(_is_repo_mount(ROOT_DIR))
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = os.path.join(tmpdir, "bad.json")
            with open(bad_file, "w", encoding="utf-8") as f:
                f.write("{invalid json")
            good_file = os.path.join(tmpdir, "good.jsonl")
            with open(good_file, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "Healthy sample text for training."}) + "\n")
            sources = [
                {"name": "broken_src", "path": bad_file, "weight": 0.5, "repeat": True},
                {"name": "good_src", "path": good_file, "weight": 0.5, "repeat": True},
            ]
            out = list(mix_sources_weighted(sources, target_stage="pretrain", seed=1, max_samples=3))
            self.assertEqual(len(out), 3)
            self.assertEqual(out[0]["_source"], "good_src")
