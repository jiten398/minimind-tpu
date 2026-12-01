"""Upload an exported minimind-tpu-instruct HuggingFace model bundle to the Hugging Face Hub."""

import argparse
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def validate_hf_bundle(model_dir: str) -> None:
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    required = ("config.json", "tokenizer.json", "tokenizer_config.json")
    missing = [f for f in required if not os.path.exists(os.path.join(model_dir, f))]
    if missing:
        raise FileNotFoundError(f"Exported HF bundle in {model_dir} is missing required files: {missing}")
    has_weights = any(
        f.endswith((".safetensors", ".bin")) for f in os.listdir(model_dir)
    )
    if not has_weights:
        raise FileNotFoundError(f"No model weight files (.safetensors or .bin) found in {model_dir}")


def push_model_bundle(
    model_dir: str,
    repo_id: str,
    private: bool = True,
    token: str | None = None,
    commit_message: str = "Upload minimind-tpu-instruct model",
) -> str:
    validate_hf_bundle(model_dir)
    from huggingface_hub import HfApi

    resolved_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=model_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_id}"


def main():
    parser = argparse.ArgumentParser(description="Push minimind-tpu-instruct bundle to Hugging Face Hub")
    parser.add_argument("--model_dir", type=str, default="../minimind-tpu-instruct", help="导出模型目录路径")
    parser.add_argument("--repo_id", type=str, required=True, help="目标 HF 仓库 ID（如 jiten398/minimind-tpu-instruct）")
    parser.add_argument("--public", action="store_true", help="创建公开仓库（默认为私有仓库）")
    parser.add_argument("--token", type=str, default=None, help="HF Access Token（默认读取环境变量 HF_TOKEN）")
    parser.add_argument("--commit_message", type=str, default="Upload minimind-tpu-instruct model")
    args = parser.parse_args()

    url = push_model_bundle(
        model_dir=args.model_dir,
        repo_id=args.repo_id,
        private=not args.public,
        token=args.token,
        commit_message=args.commit_message,
    )
    print(f"Uploaded model bundle to: {url}")


if __name__ == "__main__":
    main()
