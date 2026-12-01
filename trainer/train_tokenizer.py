# 注：不建议再重复训练tokenizer（“词典”），MiniMind已自带，此脚本仅供学习和参考。基于不同词典训练的模型将导致输出完全不统一，降低社区的模型复用性
# Note: It is not recommended to re-train the tokenizer. MiniMind already includes one. This script is for learning and reference only. Training models with different tokenizers will lead to inconsistent outputs and reduce model reusability in the community.
import argparse
import os
import sys
import json
from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataset.kaggle_sources import (
    is_mix_manifest,
    iter_normalized_source,
    load_mix_manifest,
    mix_sources_weighted,
)

DATA_PATH = '../dataset/sft_t2t_mini.jsonl'
TOKENIZER_DIR = '../model_multilingual/'
VOCAB_SIZE = 32000  # 250 * 128: TPU MXU 128-aligned and <= 32767 for 2-byte int16 packed memmap labels
SPECIAL_TOKENS_NUM = 36
MAX_LINES = 0  # 0 表示读取全部；设为正数则只取前 N 条（快速试跑）


def _row_to_tokenizer_text(row) -> str:
    if 'text' in row and row['text']:
        return str(row['text'])
    contents = [item.get('content') for item in row.get('conversations', []) if item.get('content')]
    return "\n".join(contents) if contents else ''


def get_texts(data_path, max_lines=MAX_LINES, seed=42):
    """产出用于训练 BPE 的文本，兼容单/多路径、多种Kaggle格式(.csv/.parquet/.jsonl/.txt)及mix清单。"""
    paths = [data_path] if isinstance(data_path, str) else list(data_path)
    used = 0

    if len(paths) == 1 and is_mix_manifest(paths[0]):
        manifest = load_mix_manifest(paths[0])
        stream = mix_sources_weighted(
            manifest["sources"],
            target_stage="pretrain",
            seed=seed,
            repeat_exhausted=True,
            max_samples=max_lines if max_lines > 0 else 300_000,
        )
        for row in stream:
            text = _row_to_tokenizer_text(row)
            if text.strip():
                used += 1
                yield text
    else:
        per_source_limit = (max_lines // max(len(paths), 1)) if max_lines > 0 else 0
        for p in paths:
            src_used = 0
            for row in iter_normalized_source({"path": p, "max_samples": per_source_limit}, target_stage="pretrain"):
                text = _row_to_tokenizer_text(row)
                if text.strip():
                    used += 1
                    src_used += 1
                    yield text
                    if per_source_limit and src_used >= per_source_limit:
                        break

    if used == 0:
        raise ValueError(f'{paths} 中没有可用文本，继续训练只会得到一个空词表。')


def train_tokenizer(data_path, tokenizer_dir, vocab_size, special_tokens_num=SPECIAL_TOKENS_NUM, max_lines=MAX_LINES):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    special_tokens_list = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", 
        "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", 
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", 
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"
    ]
    
    additional_tokens_list = [
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>"
    ]
    num_buffer = special_tokens_num - len(special_tokens_list + additional_tokens_list)
    buffer_tokens = [f"<|buffer{i}|>" for i in range(1, num_buffer + 1)] # 预留一定数量的token位置
    all_special_tokens = special_tokens_list + additional_tokens_list + buffer_tokens
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=all_special_tokens
    )
    texts = get_texts(data_path, max_lines=max_lines)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_tokens_list)

    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
    tokenizer.model.save(tokenizer_dir)
    tokenizer_json_path = os.path.join(tokenizer_dir, "tokenizer.json")
    with open(tokenizer_json_path, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)
    for token_info in tokenizer_data.get('added_tokens', []):
        if token_info['content'] not in special_tokens_list:
            token_info['special'] = False
    with open(tokenizer_json_path, 'w', encoding='utf-8') as f:
        json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
    
    added_tokens_decoder = {}
    for i, token in enumerate(all_special_tokens):
        idx = tokenizer.token_to_id(token)
        added_tokens_decoder[str(idx)] = {
            "content": token,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True if token in special_tokens_list else False
        }

    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": [t for t in special_tokens_list if t not in ["<|endoftext|>"]],
        "bos_token": "<|im_start|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "legacy": True,
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "unk_token": "<|endoftext|>",
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
        "chat_template": "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = '' %}\n    {%- endif %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if true %}\n            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if open_thinking is defined and open_thinking is true %}\n        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}",
        "tokenizer_class": "PreTrainedTokenizerFast"
    }

    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print("Tokenizer training completed.")

def eval_tokenizer(tokenizer_dir):
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        messages = [
            {"role": "system", "content": "You are a helpful multilingual AI assistant."},
            {"role": "user", "content": "Explain Newton's second law."},
            {"role": "assistant", "content": "Force equals mass times acceleration (F = ma)."},
            {"role": "user", "content": "इसे हिंदी में समझाएं।"},
            {"role": "assistant", "content": "बल द्रव्यमान और त्वरण के गुणनफल के बराबर होता है।"},
        ]
        new_prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        print('-' * 100)
        print('tokenizer词表长度：', len(tokenizer))
        model_inputs = tokenizer(new_prompt)
        print('encoder长度：', len(model_inputs['input_ids']))
        response = tokenizer.decode(model_inputs['input_ids'], skip_special_tokens=False)
        print('decoder一致性：', response == new_prompt, "\n")
        encode_fn = lambda s: tokenizer.encode(s)
    except Exception:
        tok = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
        print('-' * 100)
        print('tokenizer词表长度：', tok.get_vocab_size())
        encode_fn = lambda s: tok.encode(s).ids

    print('-' * 100)
    print('压缩率测试（Chars/Tokens）：')
    test_samples = [
        ("English Chat", "Large language models (LLMs) help users answer science, coding, and general knowledge questions clearly."),
        ("Hindi", "न्यूटन का गति का दूसरा नियम कहता है कि किसी वस्तु पर लगने वाला बल उसके द्रव्यमान और त्वरण के गुणनफल के बराबर होता है।"),
        ("Odia", "ନିଉଟନଙ୍କ ଗତିର ଦ୍ୱିତୀୟ ନିୟମ ଅନୁଯାୟୀ କୌଣସି ବସ୍ତୁ ଉପରେ ପ୍ରୟୋଗ କରାଯାଇଥିବା ବଳ ତାହାର ବସ୍ତୁତ୍ୱ ଏବଂ ତ୍ୱରଣର ଗୁଣଫଳ ସହ ସମାନ।"),
        ("Physics/Science", "In thermodynamics, entropy measures disorder: dS >= dQ/T. Photons carry energy E = h * nu and momentum p = h / lambda."),
        ("Python Code", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n    return -1"),
    ]

    total_compression = 0.0
    for label, text in test_samples:
        token_count = len(encode_fn(text))
        char_count = len(text)
        compression_ratio = char_count / max(token_count, 1)
        total_compression += compression_ratio
        print(f"{label:16} | chars: {char_count:4} | tokens: {token_count:3} | chars/token: {compression_ratio:.2f}")

    print(f"平均压缩率: {total_compression / len(test_samples):.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a MiniMind BPE Tokenizer (supports multilingual Kaggle mixes)")
    parser.add_argument("--mix_config", type=str, default=None, help="JSON数据源混合配置（推荐用于English+Hindi+Odia+Code+Science平衡训练）")
    parser.add_argument("--data_paths", nargs="+", default=None, help="一个或多个数据文件/目录/HF数据集名")
    parser.add_argument("--output_dir", type=str, default=TOKENIZER_DIR, help="输出tokenizer目录")
    parser.add_argument("--vocab_size", type=int, default=VOCAB_SIZE, help="词表大小（推荐32000，128倍数且兼容int16 memmap）")
    parser.add_argument("--max_samples", type=int, default=300000, help="用于训练tokenizer的总样本数上限（0=不限制）")
    parser.add_argument("--eval_only", action="store_true", help="仅评测已有tokenizer目录")
    args = parser.parse_args()

    if not args.eval_only:
        source = args.mix_config or args.data_paths or DATA_PATH
        train_tokenizer(source, args.output_dir, args.vocab_size, max_lines=args.max_samples)
    eval_tokenizer(args.output_dir)
