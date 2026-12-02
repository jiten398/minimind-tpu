"""Auto-discover attached Kaggle datasets (/kaggle/input) and build balanced mix manifests."""

import argparse
import json
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dataset.kaggle_sources import (
    detect_script_profile,
    discover_data_files,
    iter_local_file_rows,
    normalize_row_to_conversations,
    normalize_row_to_dpo,
    normalize_row_to_text,
)

# Target domain proportions for balanced multilingual + STEM + Code training
DOMAIN_WEIGHTS = {
    "en": 0.30,
    "hi": 0.20,
    "or": 0.15,
    "code": 0.15,
    "science_gk": 0.20,
}


def classify_domain(name: str, columns: list, sample_texts: list) -> str:
    lower_name = name.lower()
    col_str = " ".join(c.lower() for c in columns)
    profile = detect_script_profile(sample_texts)
    lang = profile["language"]

    if lang in ("or", "hi"):
        return lang
    if any(k in lower_name for k in ("odia", "oriya", "orwiki")):
        return "or"
    if any(k in lower_name for k in ("hindi", "hiwiki", "devanagari")):
        return "hi"
    if lang == "code" or any(k in lower_name or k in col_str for k in ("code", "python", "programming", "leetcode", "github")):
        return "code"
    if any(k in lower_name for k in ("physics", "science", "sciq", "stem", "chem", "bio", "math", "gk", "knowledge", "trivia", "quiz", "wiki", "ncert")):
        return "science_gk"
    return "en"


def inspect_dataset_dir(ds_dir: str, sample_limit: int = 32):
    files = discover_data_files(ds_dir)
    if not files:
        return None

    sample_rows = []
    for fpath in files:
        for row in iter_local_file_rows(fpath):
            sample_rows.append(row)
            if len(sample_rows) >= sample_limit:
                break
        if len(sample_rows) >= sample_limit:
            break

    if not sample_rows:
        return None

    columns = list(sample_rows[0].keys())
    texts = []
    sft_hits = 0
    pretrain_hits = 0
    dpo_hits = 0
    for row in sample_rows:
        if normalize_row_to_dpo(row):
            dpo_hits += 1
        t = normalize_row_to_text(row)
        if t:
            texts.append(t)
            pretrain_hits += 1
        if normalize_row_to_conversations(row):
            sft_hits += 1

    if pretrain_hits == 0 and sft_hits == 0 and dpo_hits == 0:
        return None

    name = os.path.basename(os.path.normpath(ds_dir))
    domain = classify_domain(name, columns, texts)
    return {
        "name": name,
        "path": ds_dir,
        "file_count": len(files),
        "domain": domain,
        "has_pretrain": pretrain_hits > 0 and dpo_hits == 0,
        "has_sft": sft_hits > 0 and dpo_hits == 0,
        "has_dpo": dpo_hits > 0,
        "columns": columns[:12],
    }


def build_stage_manifest(items: list) -> dict:
    by_domain = {}
    for item in items:
        by_domain.setdefault(item["domain"], []).append(item)
    sources = []
    for dom, group in by_domain.items():
        dom_weight = DOMAIN_WEIGHTS.get(dom, 0.15)
        per_src = round(dom_weight / len(group), 4)
        for item in group:
            sources.append({
                "name": item["name"],
                "path": item["path"],
                "domain": dom,
                "weight": max(per_src, 0.01),
                "repeat": True,
            })
    return {"repeat_exhausted": True, "sources": sources}


def build_manifests(entries: list) -> tuple:
    pretrain_items = [e for e in entries if e["has_pretrain"]]
    sft_items = [e for e in entries if e["has_sft"]]
    return build_stage_manifest(pretrain_items), build_stage_manifest(sft_items)


def build_dpo_manifest(entries: list) -> dict:
    return build_stage_manifest([e for e in entries if e.get("has_dpo")])


def _is_repo_mount(path: str) -> bool:
    if os.path.exists(os.path.join(path, "trainer", "train_tpu.py")):
        return True
    for child in os.listdir(path):
        sub = os.path.join(path, child)
        if os.path.isdir(sub) and os.path.exists(os.path.join(sub, "trainer", "train_tpu.py")):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Auto-scan Kaggle /kaggle/input datasets and emit balanced mix JSONs")
    parser.add_argument("--input_dir", type=str, default="/kaggle/input", help="Kaggle数据集挂载目录")
    parser.add_argument("--out_dir", type=str, default="../configs", help="输出 mix JSON 目录")
    parser.add_argument("--no_identity", action="store_true", help="Do not auto-append dataset/identity_indu*.jsonl")
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    entries = []
    for name in sorted(os.listdir(args.input_dir)):
        sub = os.path.join(args.input_dir, name)
        if os.path.isdir(sub):
            if _is_repo_mount(sub):
                print(f"Skipping attached repository directory: {sub}")
                continue
            info = inspect_dataset_dir(sub)
            if info:
                entries.append(info)

    if not entries:
        print(f"No supported datasets found under {args.input_dir}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    pretrain_manifest, sft_manifest = build_manifests(entries)
    dpo_manifest = build_dpo_manifest(entries)

    if not args.no_identity:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        id_sft = os.path.join(repo_root, "dataset", "identity_indu.jsonl")
        id_dpo = os.path.join(repo_root, "dataset", "identity_indu_dpo.jsonl")
        if sft_manifest["sources"] and os.path.exists(id_sft):
            sft_manifest["sources"].insert(0, {
                "name": "indu_identity",
                "path": os.path.relpath(id_sft, os.path.abspath(args.out_dir)).replace("\\", "/"),
                "domain": "identity",
                "weight": 0.04,
                "repeat": True,
            })
        if dpo_manifest["sources"] and os.path.exists(id_dpo):
            dpo_manifest["sources"].insert(0, {
                "name": "indu_identity_dpo",
                "path": os.path.relpath(id_dpo, os.path.abspath(args.out_dir)).replace("\\", "/"),
                "domain": "identity",
                "weight": 0.08,
                "repeat": True,
            })

    pre_path = os.path.join(args.out_dir, "discovered_pretrain_mix.json")
    sft_path = os.path.join(args.out_dir, "discovered_sft_mix.json")
    with open(pre_path, "w", encoding="utf-8") as f:
        json.dump(pretrain_manifest, f, indent=2, ensure_ascii=False)
    with open(sft_path, "w", encoding="utf-8") as f:
        json.dump(sft_manifest, f, indent=2, ensure_ascii=False)

    dpo_path = None
    if dpo_manifest["sources"]:
        dpo_path = os.path.join(args.out_dir, "discovered_dpo_mix.json")
        with open(dpo_path, "w", encoding="utf-8") as f:
            json.dump(dpo_manifest, f, indent=2, ensure_ascii=False)

    print(f"Discovered {len(entries)} Kaggle datasets under {args.input_dir}:")
    for e in entries:
        print(
            f"  - {e['name']:32} | domain={e['domain']:10} | files={e['file_count']:3} "
            f"| pretrain={e['has_pretrain']} | sft={e['has_sft']} | dpo={e.get('has_dpo', False)}"
        )
    print(f"Wrote {pre_path} ({len(pretrain_manifest['sources'])} sources)")
    print(f"Wrote {sft_path} ({len(sft_manifest['sources'])} sources)")
    if dpo_path:
        print(f"Wrote {dpo_path} ({len(dpo_manifest['sources'])} sources)")


if __name__ == "__main__":
    main()
