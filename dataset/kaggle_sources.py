"""Multi-format Kaggle & HuggingFace dataset loader, schema normalizer, and weighted mixer."""

import csv
import glob
import json
import os
import random
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# Allow large Wikipedia / code fields in CSVs without failing.
try:
    csv.field_size_limit(64 * 1024 * 1024)
except OverflowError:
    csv.field_size_limit(10 * 1024 * 1024)

SUPPORTED_EXTENSIONS = (".parquet", ".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt")

TEXT_COLUMN_CANDIDATES = (
    "text", "content", "article", "body", "document", "paragraph",
    "wiki_text", "code", "code_text", "func_code_string", "solution", "summary", "sentence", "passage",
)


def discover_data_files(path_or_glob: str) -> List[str]:
    """Resolve a file path, glob pattern, or directory into sorted supported data files."""
    if os.path.isfile(path_or_glob):
        return [path_or_glob]
    if os.path.isdir(path_or_glob):
        found = []
        for root, _, files in os.walk(path_or_glob):
            for name in sorted(files):
                if name.lower().endswith(SUPPORTED_EXTENSIONS):
                    found.append(os.path.join(root, name))
        return sorted(found)
    matched = sorted(
        p for p in glob.glob(path_or_glob, recursive=True)
        if os.path.isfile(p) and p.lower().endswith(SUPPORTED_EXTENSIONS)
    )
    return matched


def _iter_txt_chunks(path: str, chunk_chars: int = 4000) -> Iterator[Dict[str, str]]:
    buf = []
    cur_len = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                if cur_len >= 200:
                    yield {"text": "\n".join(buf)}
                    buf, cur_len = [], 0
                continue
            buf.append(line.rstrip("\r\n"))
            cur_len += len(line)
            if cur_len >= chunk_chars:
                yield {"text": "\n".join(buf)}
                buf, cur_len = [], 0
    if buf:
        yield {"text": "\n".join(buf)}


def _iter_parquet_rows(path: str, batch_size: int = 1024) -> Iterator[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                yield row
        return
    except ImportError:
        pass
    from datasets import load_dataset
    ds = load_dataset("parquet", data_files=path, split="train")
    for row in ds:
        yield dict(row)


def iter_local_file_rows(path: str) -> Iterator[Dict[str, Any]]:
    """Stream dict rows from .jsonl, .json, .csv, .tsv, .parquet, or .txt."""
    lower = path.lower()
    if lower.endswith((".jsonl", ".ndjson")):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        yield obj
                except json.JSONDecodeError:
                    continue
    elif lower.endswith(".json"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    yield item
        elif isinstance(data, dict):
            for key in ("data", "rows", "examples", "items", "records"):
                if isinstance(data.get(key), list):
                    for item in data[key]:
                        if isinstance(item, dict):
                            yield item
                    return
            yield data
    elif lower.endswith((".csv", ".tsv")):
        delimiter = "\t" if lower.endswith(".tsv") else ","
        with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                yield dict(row)
    elif lower.endswith(".parquet"):
        yield from _iter_parquet_rows(path)
    elif lower.endswith(".txt"):
        yield from _iter_txt_chunks(path)


def _first_nonempty(row: Dict[str, Any], keys: Sequence[str]) -> str:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def normalize_conversations(raw_convs: Any) -> Optional[List[Dict[str, str]]]:
    """Normalize OpenAI or ShareGPT conversation lists to [{'role': ..., 'content': ...}]."""
    if isinstance(raw_convs, str):
        try:
            raw_convs = json.loads(raw_convs)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_convs, list) or not raw_convs:
        return None
    role_map = {"human": "user", "user": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant", "assistant": "assistant", "system": "system", "tool": "tool"}
    out = []
    for msg in raw_convs:
        if not isinstance(msg, dict):
            continue
        raw_role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        role = role_map.get(raw_role)
        content = msg.get("content") if "content" in msg else msg.get("value")
        if role and content is not None and str(content).strip():
            item = {"role": role, "content": str(content).strip()}
            for extra in ("reasoning_content", "tools", "tool_calls"):
                if msg.get(extra) is not None:
                    item[extra] = msg[extra]
            out.append(item)
    return out if len(out) >= 2 else None


def normalize_row_to_conversations(
    row: Dict[str, Any],
    user_field: Optional[str] = None,
    assistant_field: Optional[str] = None,
    system_field: Optional[str] = None,
) -> Optional[List[Dict[str, str]]]:
    """Convert diverse Kaggle SFT/QA/Code rows into standardized MiniMind chat turns."""
    for conv_key in ("conversations", "messages"):
        if conv_key in row and row[conv_key]:
            convs = normalize_conversations(row[conv_key])
            if convs:
                return convs

    sys_text = str(row[system_field]).strip() if (system_field and row.get(system_field)) else _first_nonempty(row, ("system", "system_prompt"))

    if user_field and assistant_field:
        u = str(row.get(user_field, "")).strip()
        a = str(row.get(assistant_field, "")).strip()
        if u and a:
            msgs = [{"role": "system", "content": sys_text}] if sys_text else []
            return msgs + [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        return None

    # Alpaca / Instruction / Science / Physics / GK / Code / Camel-AI schemas
    instr = _first_nonempty(row, ("instruction", "prompt", "question", "query", "problem", "message_1", "func_documentation_string", "title", "user"))
    extra_in = _first_nonempty(row, ("input", "context", "support", "passage", "options", "choices"))
    ans = _first_nonempty(row, ("output", "response", "completion", "answer", "correct_answer", "solution", "message_2", "code", "func_code_string", "chosen", "assistant"))
    rationale = _first_nonempty(row, ("explanation", "rationale", "exp"))

    if instr and ans:
        user_msg = f"{instr}\n\n{extra_in}" if extra_in else instr
        assistant_msg = f"{ans}\n\n{rationale}" if (rationale and rationale not in ans) else ans
        msgs = [{"role": "system", "content": sys_text}] if sys_text else []
        return msgs + [{"role": "user", "content": user_msg}, {"role": "assistant", "content": assistant_msg}]
    return None


def _build_pair_conversations(
    prompt_text: str,
    answer_text: str,
    sys_text: str = "",
) -> Optional[List[Dict[str, str]]]:
    if not prompt_text or not answer_text:
        return None
    msgs = [{"role": "system", "content": sys_text}] if sys_text else []
    msgs.append({"role": "user", "content": prompt_text})
    msgs.append({"role": "assistant", "content": answer_text})
    return msgs


def normalize_row_to_dpo(
    row: Dict[str, Any],
    prompt_field: Optional[str] = None,
    chosen_field: Optional[str] = None,
    rejected_field: Optional[str] = None,
    system_field: Optional[str] = None,
) -> Optional[Dict[str, List[Dict[str, str]]]]:
    """Convert diverse HuggingFace/Kaggle preference rows into {'chosen': [...], 'rejected': [...]}."""
    sys_text = (
        str(row[system_field]).strip()
        if (system_field and row.get(system_field))
        else _first_nonempty(row, ("system", "system_prompt"))
    )

    raw_chosen = row.get(chosen_field) if chosen_field else None
    if raw_chosen is None:
        for key in ("chosen", "accepted", "winner_response"):
            if row.get(key) is not None:
                raw_chosen = row.get(key)
                break

    raw_rejected = row.get(rejected_field) if rejected_field else None
    if raw_rejected is None:
        for key in ("rejected", "declined", "loser_response"):
            if row.get(key) is not None:
                raw_rejected = row.get(key)
                break

    # Handle A/B comparison schemas such as response_a / response_b + winner
    if (raw_chosen is None or raw_rejected is None) and row.get("response_a") and row.get("response_b"):
        winner = str(row.get("winner") or row.get("label") or "").strip().lower()
        if winner in ("a", "model_a", "1", "0"):
            raw_chosen, raw_rejected = row.get("response_a"), row.get("response_b")
        elif winner in ("b", "model_b", "2"):
            raw_chosen, raw_rejected = row.get("response_b"), row.get("response_a")

    if raw_chosen is None or raw_rejected is None:
        return None

    chosen_convs = normalize_conversations(raw_chosen) if not isinstance(raw_chosen, str) or raw_chosen.lstrip().startswith("[") else None
    rejected_convs = normalize_conversations(raw_rejected) if not isinstance(raw_rejected, str) or raw_rejected.lstrip().startswith("[") else None

    if chosen_convs and rejected_convs:
        if sys_text:
            if chosen_convs[0].get("role") != "system":
                chosen_convs = [{"role": "system", "content": sys_text}] + chosen_convs
            if rejected_convs[0].get("role") != "system":
                rejected_convs = [{"role": "system", "content": sys_text}] + rejected_convs
        return {"chosen": chosen_convs, "rejected": rejected_convs}

    prompt_text = (
        str(row[prompt_field]).strip()
        if (prompt_field and row.get(prompt_field) is not None)
        else _first_nonempty(row, ("prompt", "question", "instruction", "query", "input"))
    )
    if not prompt_field and prompt_text:
        extra_ctx = _first_nonempty(row, ("context",))
        if extra_ctx and extra_ctx not in prompt_text:
            prompt_text = f"{prompt_text}\n\n{extra_ctx}"
    chosen_str = raw_chosen if isinstance(raw_chosen, str) else ""
    rejected_str = raw_rejected if isinstance(raw_rejected, str) else ""

    c_msgs = _build_pair_conversations(prompt_text, chosen_str.strip(), sys_text=sys_text)
    r_msgs = _build_pair_conversations(prompt_text, rejected_str.strip(), sys_text=sys_text)
    if c_msgs and r_msgs:
        return {"chosen": c_msgs, "rejected": r_msgs}
    return None


def normalize_row_to_text(row: Dict[str, Any], text_field: Optional[str] = None) -> str:
    """Convert raw corpus, QA, code, or chat rows into clean pretraining text."""
    if text_field and row.get(text_field) is not None and str(row[text_field]).strip():
        body = str(row[text_field]).strip()
        title = _first_nonempty(row, ("title", "heading"))
        if title and text_field != "title" and not body.startswith(title):
            return f"{title}\n\n{body}"
        return body

    for conv_key in ("conversations", "messages"):
        convs = normalize_conversations(row.get(conv_key))
        if convs:
            return "\n".join(f"{m['role']}: {m['content']}" for m in convs)

    title = _first_nonempty(row, ("title", "heading", "problem_name"))
    body = _first_nonempty(row, TEXT_COLUMN_CANDIDATES)
    if body:
        if title and not body.startswith(title):
            return f"{title}\n\n{body}"
        return body

    # Fallback: format QA / instruction pairs as plain text for mid-training / pretraining.
    convs = normalize_row_to_conversations(row)
    if convs:
        return "\n".join(f"{m['role']}: {m['content']}" for m in convs if m["role"] != "system")
    return ""


def detect_script_profile(texts: Iterable[str]) -> Dict[str, Any]:
    """Detect dominant script/domain across sample texts (English, Hindi, Odia, Code)."""
    counts = {"latin": 0, "devanagari": 0, "odia": 0, "cjk": 0, "other_alpha": 0}
    code_hits = 0
    total_samples = 0
    code_re = re.compile(r"\b(def|class|import|return|function|const|let|public|SELECT|FROM)\b|[{};]|=>")

    for text in texts:
        if not text:
            continue
        total_samples += 1
        if code_re.search(text):
            code_hits += 1
        for ch in text[:1000]:
            cp = ord(ch)
            if 0x0900 <= cp <= 0x097F:
                counts["devanagari"] += 1
            elif 0x0B00 <= cp <= 0x0B7F:
                counts["odia"] += 1
            elif 0x4E00 <= cp <= 0x9FFF:
                counts["cjk"] += 1
            elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                counts["latin"] += 1
            elif ch.isalpha():
                counts["other_alpha"] += 1

    total_alpha = max(sum(counts.values()), 1)
    if counts["odia"] / total_alpha > 0.20:
        lang = "or"
    elif counts["devanagari"] / total_alpha > 0.20:
        lang = "hi"
    elif counts["cjk"] / total_alpha > 0.20:
        lang = "zh"
    elif total_samples > 0 and (code_hits / total_samples) > 0.35:
        lang = "code"
    else:
        lang = "en"
    return {"language": lang, "char_counts": counts, "code_ratio": round(code_hits / max(total_samples, 1), 3)}


def iter_source_rows(source: Dict[str, Any], worker_id: int = 0, num_workers: int = 1) -> Iterator[Dict[str, Any]]:
    """Yield raw rows from a single local (file/dir/glob) or HuggingFace source config."""
    path = source["path"]
    max_samples = int(source.get("max_samples", 0) or 0)
    files = discover_data_files(path)

    def _raw_iter():
        if files:
            for fpath in files:
                yield from iter_local_file_rows(fpath)
        else:
            from datasets import load_dataset
            load_kwargs = {"split": source.get("hf_split", "train"), "streaming": True}
            if source.get("hf_data_dir"):
                load_kwargs["data_dir"] = source["hf_data_dir"]
            ds = load_dataset(
                path,
                source.get("hf_config"),
                **load_kwargs,
            )
            for row in ds:
                yield dict(row)

    yielded = 0
    for idx, row in enumerate(_raw_iter()):
        if num_workers > 1 and (idx % num_workers) != worker_id:
            continue
        yield row
        yielded += 1
        if max_samples > 0 and yielded >= max_samples:
            break


def iter_normalized_source(
    source: Dict[str, Any],
    target_stage: str,
    worker_id: int = 0,
    num_workers: int = 1,
) -> Iterator[Dict[str, Any]]:
    """Yield normalized pretrain, sft, or dpo dicts for a source."""
    text_field = source.get("text_field")
    user_field = source.get("user_field")
    assistant_field = source.get("assistant_field")
    system_field = source.get("system_field")
    prompt_field = source.get("prompt_field")
    chosen_field = source.get("chosen_field")
    rejected_field = source.get("rejected_field")
    prefix = source.get("prefix", "")

    for row in iter_source_rows(source, worker_id=worker_id, num_workers=num_workers):
        if target_stage == "sft":
            convs = normalize_row_to_conversations(row, user_field, assistant_field, system_field)
            if convs:
                if prefix and convs[0]["role"] != "system":
                    convs = [{"role": "system", "content": prefix}] + convs
                yield {"conversations": convs, "_source": source.get("name", source["path"])}
        elif target_stage == "dpo":
            pair = normalize_row_to_dpo(
                row,
                prompt_field=prompt_field,
                chosen_field=chosen_field,
                rejected_field=rejected_field,
                system_field=system_field,
            )
            if pair:
                if prefix:
                    if pair["chosen"][0]["role"] != "system":
                        pair["chosen"] = [{"role": "system", "content": prefix}] + pair["chosen"]
                    if pair["rejected"][0]["role"] != "system":
                        pair["rejected"] = [{"role": "system", "content": prefix}] + pair["rejected"]
                pair["_source"] = source.get("name", source["path"])
                yield pair
        else:
            text = normalize_row_to_text(row, text_field=text_field)
            if text:
                if prefix:
                    text = f"{prefix}{text}"
                yield {"text": text, "_source": source.get("name", source["path"])}


def _resolve_manifest_source_path(raw_path: str, manifest_dir: str) -> str:
    """Resolve relative local dataset paths against the manifest directory so CWD does not matter."""
    if not raw_path or os.path.exists(raw_path) or glob.glob(raw_path, recursive=True):
        return raw_path
    for base_dir in (manifest_dir, os.path.dirname(manifest_dir)):
        candidate = os.path.normpath(os.path.join(base_dir, raw_path))
        if os.path.exists(candidate) or glob.glob(candidate, recursive=True):
            return candidate
    return raw_path


def load_mix_manifest(mix_path: str) -> Dict[str, Any]:
    abs_mix = os.path.abspath(mix_path)
    manifest_dir = os.path.dirname(abs_mix)
    with open(abs_mix, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or not cfg.get("sources"):
        raise ValueError(f"Mix manifest {mix_path} must be a JSON object with a non-empty 'sources' list.")
    resolved_sources = []
    for src in cfg["sources"]:
        src_copy = dict(src)
        if src_copy.get("path"):
            src_copy["path"] = _resolve_manifest_source_path(src_copy["path"], manifest_dir)
        resolved_sources.append(src_copy)
    cfg = dict(cfg)
    cfg["sources"] = resolved_sources
    return cfg


def is_mix_manifest(path: str) -> bool:
    if not os.path.isfile(path) or not path.lower().endswith(".json"):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return isinstance(obj, dict) and isinstance(obj.get("sources"), list)
    except Exception:
        return False


def mix_sources_weighted(
    sources: List[Dict[str, Any]],
    target_stage: str,
    seed: int = 42,
    worker_id: int = 0,
    num_workers: int = 1,
    repeat_exhausted: bool = False,
    max_samples: int = 0,
) -> Iterator[Dict[str, Any]]:
    """Interleave normalized samples across multiple sources according to source weights."""
    if not sources:
        return
    rng = random.Random(seed + worker_id * 1009)
    active = []
    for s in sources:
        w = float(s.get("weight", 1.0))
        if w <= 0:
            continue
        it = iter_normalized_source(s, target_stage=target_stage, worker_id=worker_id, num_workers=num_workers)
        active.append([s, it, w, bool(s.get("repeat", repeat_exhausted))])

    yielded = 0
    last_err = None
    try:
        while active:
            weights = [entry[2] for entry in active]
            idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
            src, it, weight, should_repeat = active[idx]
            try:
                sample = next(it)
            except StopIteration:
                if should_repeat:
                    new_it = iter_normalized_source(src, target_stage=target_stage, worker_id=worker_id, num_workers=num_workers)
                    try:
                        sample = next(new_it)
                        active[idx][1] = new_it
                    except StopIteration:
                        active.pop(idx)
                        continue
                    except Exception as exc:
                        last_err = exc
                        print(f"[Mix] Warning: skipping source '{src.get('name', src.get('path'))}' after error: {exc}", flush=True)
                        active.pop(idx)
                        continue
                else:
                    active.pop(idx)
                    continue
            except Exception as exc:
                last_err = exc
                print(f"[Mix] Warning: skipping source '{src.get('name', src.get('path'))}' after error: {exc}", flush=True)
                active.pop(idx)
                continue

            yield sample
            yielded += 1
            if max_samples > 0 and yielded >= max_samples:
                break
    finally:
        for _, it, _, _ in active:
            if hasattr(it, "close"):
                it.close()

    if yielded == 0 and last_err is not None:
        raise RuntimeError(f"All mix sources failed to yield samples. Last error: {last_err}") from last_err
