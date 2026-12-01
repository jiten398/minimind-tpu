"""Offline tokenizer + sequence packer producing zero-copy binary memmaps for TPU/GPU training."""

import argparse
from collections import Counter
import json
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import AutoTokenizer

from dataset.kaggle_sources import (
    is_mix_manifest,
    iter_normalized_source,
    load_mix_manifest,
    mix_sources_weighted,
)
from dataset.lm_dataset import build_sft_tokens_and_labels
from dataset.packing_utils import PackedMemmapWriter, pack_token_stream


def main():
    parser = argparse.ArgumentParser(description="Pre-tokenize & pack single or mixed Kaggle/HF datasets into memmap blocks")
    parser.add_argument("--input", type=str, default=None, help="输入文件(.jsonl/.csv/.parquet/.json/.txt)、Kaggle目录、mix清单或HF数据集名")
    parser.add_argument("--mix_config", type=str, default=None, help="多数据源混合清单 JSON 路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出打包 memmap 目录")
    parser.add_argument("--stage", type=str, default="pretrain", choices=["pretrain", "sft"])
    parser.add_argument("--seq_len", type=int, default=2048, help="打包块序列长度（建议128倍数）")
    parser.add_argument("--tokenizer_path", type=str, default="../model", help="Tokenizer 目录（多语种请传 ../model_multilingual）")
    parser.add_argument("--text_field", type=str, default=None, help="Pretrain 文本字段名（默认自动识别）")
    parser.add_argument("--hf_config", type=str, default=None, help="HuggingFace 数据集配置名")
    parser.add_argument("--hf_split", type=str, default="train", help="HuggingFace split")
    parser.add_argument("--max_tokens", type=int, default=0, help="最多打包多少真实 token（0=全部）")
    parser.add_argument("--max_open_bins", type=int, default=16, help="最佳适应打包缓冲桶数量")
    parser.add_argument("--seed", type=int, default=42, help="混合采样随机种子")
    parser.add_argument("--drop_remainder", action="store_true", help="丢弃不足一半长度的末尾余块")
    args = parser.parse_args()

    if not args.mix_config and not args.input:
        raise ValueError("必须提供 --input 或 --mix_config")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
    eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids
    source_counts = Counter()

    def _raw_rows():
        mix_path = args.mix_config or (args.input if is_mix_manifest(args.input) else None)
        if mix_path:
            manifest = load_mix_manifest(mix_path)
            yield from mix_sources_weighted(
                manifest["sources"],
                target_stage=args.stage,
                seed=args.seed,
                repeat_exhausted=bool(manifest.get("repeat_exhausted", args.max_tokens > 0)),
            )
        else:
            src_cfg = {
                "name": os.path.basename(os.path.normpath(args.input)) or args.input,
                "path": args.input,
                "text_field": args.text_field,
                "hf_config": args.hf_config,
                "hf_split": args.hf_split,
            }
            yield from iter_normalized_source(src_cfg, target_stage=args.stage)

    def doc_iter():
        bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
        for row in _raw_rows():
            source_counts[row.get("_source", "default")] += 1
            if args.stage == "sft":
                convs = row.get("conversations")
                if not convs:
                    continue
                yield build_sft_tokens_and_labels(convs, tokenizer, bos_id, eos_id, args.seq_len)
            else:
                text = row.get("text", "")
                if not text:
                    continue
                toks = tokenizer(
                    str(text),
                    add_special_tokens=False,
                    max_length=args.seq_len - 2,
                    truncation=True,
                ).input_ids
                ids = [bos] + toks + [eos]
                yield ids, list(ids)

    writer = PackedMemmapWriter(
        out_dir=args.output_dir,
        seq_len=args.seq_len,
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        stage=args.stage,
    )

    for ids, lbls, pos, seg, real_tokens in pack_token_stream(
        doc_iter(),
        seq_len=args.seq_len,
        pad_token_id=tokenizer.pad_token_id,
        vocab_size=len(tokenizer),
        max_open_bins=args.max_open_bins,
        drop_remainder=args.drop_remainder,
    ):
        writer.write_block(ids, lbls, pos, seg, real_tokens)
        if writer.num_blocks % 5000 == 0:
            print(
                f"[Packer] blocks={writer.num_blocks:,} real_tokens={writer.total_real_tokens:,}",
                flush=True,
            )
        if args.max_tokens > 0 and writer.total_real_tokens >= args.max_tokens:
            break

    meta = writer.finalize()
    meta["source_sample_counts"] = dict(source_counts)
    with open(os.path.join(args.output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[Packer] Done: {json.dumps(meta, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
