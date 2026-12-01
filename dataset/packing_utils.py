"""Sequence packing and zero-copy binary memmap utilities for static-shape TPU/GPU training."""

import json
import os
from typing import Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np


def _choose_dtypes(vocab_size: int, seq_len: int) -> Dict[str, str]:
    id_dtype = "uint16" if vocab_size <= 65535 else "int32"
    signed_dtype = "int16" if vocab_size <= 32767 and seq_len <= 32767 else "int32"
    return {
        "input_ids": id_dtype,
        "labels": signed_dtype,
        "position_ids": "int16" if seq_len <= 32767 else "int32",
        "segment_ids": "int16",
    }


def _pad_block(
    ids: list,
    lbls: list,
    pos: list,
    seg: list,
    seq_len: int,
    pad_token_id: int,
    dtypes: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    real_tokens = len(ids)
    pad_len = seq_len - real_tokens
    if pad_len > 0:
        ids = ids + [pad_token_id] * pad_len
        lbls = lbls + [-100] * pad_len
        pos = pos + [0] * pad_len
        seg = seg + [0] * pad_len
    return (
        np.asarray(ids, dtype=dtypes["input_ids"]),
        np.asarray(lbls, dtype=dtypes["labels"]),
        np.asarray(pos, dtype=dtypes["position_ids"]),
        np.asarray(seg, dtype=dtypes["segment_ids"]),
        real_tokens,
    )


def pack_token_stream(
    doc_iter: Iterable[Tuple[Sequence[int], Sequence[int]]],
    seq_len: int,
    pad_token_id: int,
    vocab_size: int = 6400,
    max_open_bins: int = 16,
    drop_remainder: bool = False,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Pack variable-length (input_ids, labels) documents into fixed-length chunks.

    Each chunk has static shape `(seq_len,)`:
    - `position_ids` resets to `0..L-1` at every document boundary.
    - `segment_ids` assigns unique positive IDs (`1, 2, ...`) per packed document and `0` for padding.
    - `labels` masks the first token of every packed document (`-100`) so shifted next-token loss
      never crosses a document boundary.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    max_open_bins = max(1, max_open_bins)
    dtypes = _choose_dtypes(vocab_size, seq_len)

    # Each bin: [ids, lbls, pos, seg, next_seg_id]
    open_bins = []

    def _flush_bin(bin_idx: int):
        ids, lbls, pos, seg, _ = open_bins.pop(bin_idx)
        return _pad_block(ids, lbls, pos, seg, seq_len, pad_token_id, dtypes)

    for raw_ids, raw_lbls in doc_iter:
        n = len(raw_ids)
        if n < 2:
            continue
        if len(raw_lbls) != n:
            raise ValueError(f"Mismatched token/label length: {n} vs {len(raw_lbls)}")

        doc_ids = list(raw_ids)
        doc_lbls = list(raw_lbls)
        # Never compute next-token loss across a preceding document boundary into index 0 of this doc.
        doc_lbls[0] = -100

        # Long documents exceeding seq_len are chunked contiguously while preserving positions modulo max_pos.
        offset = 0
        while offset < n:
            chunk_end = min(offset + seq_len, n)
            chunk_ids = doc_ids[offset:chunk_end]
            chunk_lbls = doc_lbls[offset:chunk_end]
            if offset > 0:
                chunk_lbls[0] = -100
            chunk_len = len(chunk_ids)
            chunk_pos = list(range(offset, chunk_end))
            offset = chunk_end
            if chunk_len < 2:
                continue

            if chunk_len == seq_len:
                yield _pad_block(
                    chunk_ids,
                    chunk_lbls,
                    chunk_pos,
                    [1] * seq_len,
                    seq_len,
                    pad_token_id,
                    dtypes,
                )
                continue

            # Best-fit bin search: smallest remaining capacity that fits chunk_len.
            best_idx = -1
            best_rem = seq_len + 1
            for idx, b in enumerate(open_bins):
                rem = seq_len - len(b[0])
                if rem >= chunk_len and rem < best_rem:
                    best_rem = rem
                    best_idx = idx

            if best_idx >= 0:
                b = open_bins[best_idx]
                seg_id = b[4]
                b[0].extend(chunk_ids)
                b[1].extend(chunk_lbls)
                b[2].extend(chunk_pos)
                b[3].extend([seg_id] * chunk_len)
                b[4] = seg_id + 1
                if len(b[0]) == seq_len:
                    yield _flush_bin(best_idx)
            else:
                if len(open_bins) >= max_open_bins:
                    # Flush the fullest bin to make room.
                    fullest_idx = max(range(len(open_bins)), key=lambda i: len(open_bins[i][0]))
                    yield _flush_bin(fullest_idx)
                open_bins.append([chunk_ids, chunk_lbls, chunk_pos, [1] * chunk_len, 2])

    # Flush remaining bins sorted fullest-first.
    open_bins.sort(key=lambda b: len(b[0]), reverse=True)
    while open_bins:
        if drop_remainder and len(open_bins[0][0]) < seq_len // 2:
            open_bins.pop(0)
            continue
        yield _flush_bin(0)


class PackedMemmapWriter:
    """Stream packed blocks to flat binary memmap files + meta.json."""

    def __init__(self, out_dir: str, seq_len: int, vocab_size: int = 6400, pad_token_id: int = 0, stage: str = "pretrain"):
        self.out_dir = out_dir
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.stage = stage
        self.dtypes = _choose_dtypes(vocab_size, seq_len)
        os.makedirs(out_dir, exist_ok=True)
        self._files = {
            name: open(os.path.join(out_dir, f"{name}.bin"), "wb")
            for name in ("input_ids", "labels", "position_ids", "segment_ids")
        }
        self.num_blocks = 0
        self.total_real_tokens = 0

    def write_block(self, input_ids: np.ndarray, labels: np.ndarray, position_ids: np.ndarray, segment_ids: np.ndarray, real_tokens: int) -> None:
        self._files["input_ids"].write(np.asarray(input_ids, dtype=self.dtypes["input_ids"]).tobytes())
        self._files["labels"].write(np.asarray(labels, dtype=self.dtypes["labels"]).tobytes())
        self._files["position_ids"].write(np.asarray(position_ids, dtype=self.dtypes["position_ids"]).tobytes())
        self._files["segment_ids"].write(np.asarray(segment_ids, dtype=self.dtypes["segment_ids"]).tobytes())
        self.num_blocks += 1
        self.total_real_tokens += int(real_tokens)

    def finalize(self) -> Dict:
        for f in self._files.values():
            f.close()
        total_slots = self.num_blocks * self.seq_len
        meta = {
            "num_blocks": self.num_blocks,
            "seq_len": self.seq_len,
            "vocab_size": self.vocab_size,
            "pad_token_id": self.pad_token_id,
            "stage": self.stage,
            "total_real_tokens": self.total_real_tokens,
            "total_slots": total_slots,
            "packing_efficiency": round(self.total_real_tokens / max(total_slots, 1), 4),
            "dtypes": self.dtypes,
        }
        with open(os.path.join(self.out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        return meta


def load_packed_memmap_meta(data_dir: str) -> Dict:
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing packed memmap metadata at {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)
