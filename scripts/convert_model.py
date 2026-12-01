import os
import sys
import json

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, merge_lora
from trainer.tpu_utils import export_dcp_to_pth

warnings.filterwarnings('ignore', category=UserWarning)


def _patch_transformers_v5_metadata(transformers_path, cfg):
    if int(transformers.__version__.split('.')[0]) < 5:
        return
    tokenizer_config_path = os.path.join(transformers_path, "tokenizer_config.json")
    config_path = os.path.join(transformers_path, "config.json")
    if os.path.exists(tokenizer_config_path):
        with open(tokenizer_config_path, 'r', encoding='utf-8') as f:
            tok_cfg = json.load(f)
        tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        tok_cfg.setdefault("extra_special_tokens", {})
        with open(tokenizer_config_path, 'w', encoding='utf-8') as f:
            json.dump(tok_cfg, f, indent=2, ensure_ascii=False)
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        config['rope_theta'] = cfg.rope_theta
        config['rope_scaling'] = None
        config.pop('rope_parameters', None)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)


def build_hf_model_card(model_name, param_count_b, vocab_size, max_pos_emb, repo_url="https://github.com/jiten398/minimind-tpu"):
    return f"""---
language:
- en
- hi
- or
- zh
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- minimind
- minimind-tpu-instruct
- instruct
- tpu
- multilingual
- hindi
- odia
- science
- physics
- code
---

# {model_name}

`{model_name}` (**Indu**, developed by **IndusNeural**) is a **{param_count_b:.2f}B**-parameter multilingual instruction-tuned language model trained from scratch on **Kaggle TPU v5e-8** (`Pretrain -> SFT -> DPO`) using PyTorch/XLA SPMD + FSDPv2.

- **Capabilities**: English conversation, Hindi, Odia, Python/programming, Physics, Science, and General Knowledge
- **Architecture**: Qwen3-compatible GQA/SwiGLU/RoPE (`vocab_size={vocab_size}`, `max_position_embeddings={max_pos_emb}`)
- **Code & Training Recipes**: [{repo_url}]({repo_url})

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "{model_name}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [
    {{"role": "system", "content": "You are Indu, a helpful multilingual AI assistant developed by IndusNeural."}},
    {{"role": "user", "content": "Who are you, and can you explain Newton's second law with a short Python simulation?"}},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.9, do_sample=True)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""


def write_instruct_artifacts(hf_path, cfg, param_count, model_name="minimind-tpu-instruct"):
    os.makedirs(hf_path, exist_ok=True)
    gen_cfg = {
        "bos_token_id": int(getattr(cfg, "bos_token_id", 1)),
        "eos_token_id": int(getattr(cfg, "eos_token_id", 2)),
        "pad_token_id": int(getattr(cfg, "pad_token_id", 0) or 0),
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.05,
        "max_new_tokens": min(2048, int(getattr(cfg, "max_position_embeddings", 2048))),
    }
    with open(os.path.join(hf_path, "generation_config.json"), 'w', encoding='utf-8') as f:
        json.dump(gen_cfg, f, indent=2)

    card_path = os.path.join(hf_path, "README.md")
    with open(card_path, 'w', encoding='utf-8') as f:
        f.write(build_hf_model_card(
            model_name=model_name,
            param_count_b=param_count / 1e9,
            vocab_size=cfg.vocab_size,
            max_pos_emb=cfg.max_position_embeddings,
        ))


def _save_tokenizer_for_instruct(tokenizer_dir, hf_path, cfg):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    tokenizer.model_max_length = int(cfg.max_position_embeddings)
    tokenizer.save_pretrained(hf_path)
    return tokenizer


def convert_torch2transformers_minimind(torch_path, transformers_path, dtype=torch.float16, tokenizer_dir='../model/', cfg=None):
    cfg = cfg or lm_config
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    model = MiniMindForCausalLM(cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(dtype)
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6:.2f} M = {model_params / 1e9:.3f} B (Billion)')
    model.save_pretrained(transformers_path, safe_serialization=False)
    _save_tokenizer_for_instruct(tokenizer_dir, transformers_path, cfg)
    _patch_transformers_v5_metadata(transformers_path, cfg)
    print(f"模型已保存为 Transformers-MiniMind 格式: {transformers_path}")
    return model_params


# Qwen3ForCausalLM/Qwen3MoeForCausalLM 结构兼容生态
def convert_torch2transformers(torch_path, transformers_path, dtype=torch.float16, tokenizer_dir='../model/', cfg=None):
    cfg = cfg or lm_config
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    common_config = {
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "tie_word_embeddings": cfg.tie_word_embeddings,
    }
    if not cfg.use_moe:
        qwen_config = Qwen3Config(**common_config, use_sliding_window=False, sliding_window=None)
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            moe_intermediate_size=cfg.moe_intermediate_size,
            norm_topk_prob=cfg.norm_topk_prob,
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        if int(transformers.__version__.split('.')[0]) >= 5:
            new_sd = {k: v for k, v in state_dict.items() if 'experts.' not in k or 'gate.weight' in k}
            for l in range(cfg.num_hidden_layers):
                p = f'model.layers.{l}.mlp.experts'
                new_sd[f'{p}.gate_up_proj'] = torch.cat(
                    [
                        torch.stack([state_dict[f'{p}.{e}.gate_proj.weight'] for e in range(cfg.num_experts)]),
                        torch.stack([state_dict[f'{p}.{e}.up_proj.weight'] for e in range(cfg.num_experts)]),
                    ],
                    dim=1,
                )
                new_sd[f'{p}.down_proj'] = torch.stack([state_dict[f'{p}.{e}.down_proj.weight'] for e in range(cfg.num_experts)])
            state_dict = new_sd

    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(dtype)
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6:.2f} M = {model_params / 1e9:.3f} B (Billion)')
    _save_tokenizer_for_instruct(tokenizer_dir, transformers_path, cfg)
    _patch_transformers_v5_metadata(transformers_path, cfg)
    print(f"模型已保存为 Transformers 格式: {transformers_path}")
    return model_params


def export_instruct_hf_bundle(
    torch_path,
    hf_path,
    lm_config,
    tokenizer_dir='../model/',
    hf_format='qwen3',
    dtype=torch.bfloat16,
    model_name='minimind-tpu-instruct',
):
    """Export a complete HuggingFace instruct model directory with weights, tokenizer, generation_config, and Model Card."""
    if hf_format == 'minimind':
        param_count = convert_torch2transformers_minimind(
            torch_path, hf_path, dtype=dtype, tokenizer_dir=tokenizer_dir, cfg=lm_config
        )
    else:
        param_count = convert_torch2transformers(
            torch_path, hf_path, dtype=dtype, tokenizer_dir=tokenizer_dir, cfg=lm_config
        )
    write_instruct_artifacts(hf_path, lm_config, param_count=param_count, model_name=model_name)
    print(f"Instruct HF 完整发布包已生成: {hf_path} (generation_config.json + README.md)")
    return hf_path


def convert_transformers2torch(transformers_path, torch_path):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, torch_path)
    print(f"模型已保存为 PyTorch 格式: {torch_path}")


def convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path, lora_rank=16, cfg=None):
    cfg = cfg or lm_config
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm_model = MiniMindForCausalLM(cfg).to(device)
    state_dict = torch.load(base_torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model, rank=lora_rank)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA 已合并并保存为基模结构 PyTorch 格式: {merged_torch_path}")


def convert_jinja_to_json(jinja_path):
    with open(jinja_path, 'r', encoding='utf-8') as f:
        template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path, output_path):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    template = config['chat_template']
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(template)
    print(f"模板已保存为 jinja 文件: {output_path}")


def _resolve_default_torch_path(save_dir, weight, cfg):
    moe_suffix = '_moe' if cfg.use_moe else ''
    if weight:
        return os.path.join(save_dir, f"{weight}_{cfg.hidden_size}{moe_suffix}.pth")
    for prefix in ("dpo", "minimind_tpu_instruct", "full_sft"):
        candidate = os.path.join(save_dir, f"{prefix}_{cfg.hidden_size}{moe_suffix}.pth")
        if os.path.exists(candidate):
            return candidate
    return os.path.join(save_dir, f"full_sft_{cfg.hidden_size}{moe_suffix}.pth")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="MiniMind Model Format Converter")
    parser.add_argument(
        "--mode",
        type=str,
        default="export_instruct",
        choices=["export_instruct", "torch2hf", "torch2minimind", "hf2torch", "dcp2torch"],
        help="转换模式（export_instruct 生成完整 HuggingFace Instruct 发布目录）",
    )
    parser.add_argument("--preset", type=str, default=None, help="模型预设（如 64m, 198m-moe, 1b-tpu）")
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_hidden_layers", type=int, default=8)
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--tokenizer_path", type=str, default="../model/")
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1])
    parser.add_argument("--save_dir", type=str, default="../out", help="PyTorch 权重目录（未传 --torch_path 时使用）")
    parser.add_argument("--weight", type=str, default=None, help="权重前缀（如 dpo, full_sft；默认自动检测 dpo -> full_sft）")
    parser.add_argument("--torch_path", type=str, default=None)
    parser.add_argument("--hf_path", type=str, default="../minimind-tpu-instruct")
    parser.add_argument("--hf_format", type=str, default="qwen3", choices=["qwen3", "minimind"])
    parser.add_argument("--model_name", type=str, default="minimind-tpu-instruct")
    parser.add_argument("--dcp_step_dir", type=str, default=None, help="TPU SPMD checkpoint step 目录（如 ../checkpoints_tpu/dpo_2048/step_00001000）")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    cli_args = parser.parse_args()

    dtype = torch.bfloat16 if cli_args.dtype == "bfloat16" else torch.float16
    tok_vocab = len(AutoTokenizer.from_pretrained(cli_args.tokenizer_path))
    vocab_override = cli_args.vocab_size if cli_args.vocab_size is not None else tok_vocab
    if cli_args.preset:
        lm_config = MiniMindConfig.from_preset(cli_args.preset, vocab_size=vocab_override, use_moe=bool(cli_args.use_moe) if cli_args.use_moe else False)
    else:
        lm_config = MiniMindConfig(hidden_size=cli_args.hidden_size, num_hidden_layers=cli_args.num_hidden_layers, vocab_size=vocab_override, use_moe=bool(cli_args.use_moe))

    torch_path = cli_args.torch_path or _resolve_default_torch_path(cli_args.save_dir, cli_args.weight, lm_config)

    if cli_args.mode == "dcp2torch":
        if not cli_args.dcp_step_dir:
            raise ValueError("--dcp_step_dir is required for dcp2torch mode")
        out = export_dcp_to_pth(cli_args.dcp_step_dir, torch_path, dtype=dtype)
        print(f"SPMD DCP checkpoint 已合并导出为 PyTorch 格式: {out}")
    elif cli_args.mode == "export_instruct":
        export_instruct_hf_bundle(
            torch_path=torch_path,
            hf_path=cli_args.hf_path,
            lm_config=lm_config,
            tokenizer_dir=cli_args.tokenizer_path,
            hf_format=cli_args.hf_format,
            dtype=dtype,
            model_name=cli_args.model_name,
        )
    elif cli_args.mode == "torch2hf":
        convert_torch2transformers(torch_path, cli_args.hf_path, dtype=dtype, tokenizer_dir=cli_args.tokenizer_path, cfg=lm_config)
    elif cli_args.mode == "torch2minimind":
        convert_torch2transformers_minimind(torch_path, cli_args.hf_path, dtype=dtype, tokenizer_dir=cli_args.tokenizer_path, cfg=lm_config)
    elif cli_args.mode == "hf2torch":
        convert_transformers2torch(cli_args.hf_path, torch_path)
