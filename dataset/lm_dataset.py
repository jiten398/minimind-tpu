from torch.utils.data import Dataset, IterableDataset, get_worker_info
import torch
import json
import os
import random
import numpy as np
from datasets import load_dataset, Features, Sequence, Value
from dataset.packing_utils import pack_token_stream, load_packed_memmap_meta
from dataset.kaggle_sources import (
    is_mix_manifest,
    iter_normalized_source,
    load_mix_manifest,
    mix_sources_weighted,
)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def pre_processing_chat(conversations, add_system_ratio=0.2):
    # tool use 数据完整保留不做处理
    if any(conv.get('tools') for conv in conversations): return conversations

    SYSTEM_PROMPTS = [
        "You are Indu, a helpful and knowledgeable AI assistant developed by IndusNeural.",
        "You are Indu, an AI assistant built by IndusNeural. Please answer user questions clearly and accurately.",
        "You are Indu, a multilingual AI assistant created by IndusNeural, skilled in English, Hindi, Odia, coding, science, and general knowledge.",
        "You are a friendly and accurate AI assistant named Indu, developed by IndusNeural.",
        "You are Indu, developed by IndusNeural. Provide concise, accurate, and helpful answers.",
        "आप इंदु (Indu) हैं, जिसे IndusNeural द्वारा विकसित किया गया है। उपयोगकर्ता के प्रश्नों का स्पष्ट और सटीक उत्तर दें।",
        "आप IndusNeural द्वारा विकसित एक सहायक AI मॉडल इंदु (Indu) हैं।",
        "ଆପଣ ଇନ୍ଦୁ (Indu), IndusNeural ଦ୍ୱାରା ବିକଶିତ ଏକ ସହାୟକ AI ମଡେଲ୍। ସ୍ପଷ୍ଟ ଏବଂ ସଠିକ୍ ଉତ୍ତର ଦିଅନ୍ତୁ।",
    ]
    # 概率性添加system
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    # 以80%概率移除空思考标签
    if '<think>\n\n</think>\n\n' in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content

def format_chat_prompt(conversations, tokenizer):
    messages = []
    tools = None
    for message in conversations:
        message = dict(message)
        if message.get("role") == "system" and message.get("tools"):
            tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
        if message.get("tool_calls") and isinstance(message["tool_calls"], str):
            message["tool_calls"] = json.loads(message["tool_calls"])
        messages.append(message)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        tools=tools,
    )


def build_assistant_mask(input_ids, bos_id, eos_id, max_length=None, keep_tokens=False):
    """Build assistant-only mask (token IDs / -100 if keep_tokens=True, else 1 / 0)."""
    limit = len(input_ids) if max_length is None else min(len(input_ids), max_length)
    result = [-100 if keep_tokens else 0] * len(input_ids)
    i = 0
    while i < len(input_ids):
        if input_ids[i:i + len(bos_id)] == bos_id:
            start = i + len(bos_id)
            end = start
            while end < len(input_ids):
                if input_ids[end:end + len(eos_id)] == eos_id:
                    break
                end += 1
            for j in range(start, min(end + len(eos_id), limit)):
                result[j] = input_ids[j] if keep_tokens else 1
            i = end + len(eos_id) if end < len(input_ids) else len(input_ids)
        else:
            i += 1
    return result


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json', data_files=data_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
        self.samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        return format_chat_prompt(conversations, self.tokenizer)

    def generate_labels(self, input_ids):
        return build_assistant_mask(
            input_ids, self.bos_id, self.eos_id, max_length=self.max_length, keep_tokens=True
        )

    def __getitem__(self, index):
        sample = self.samples[index]
        conversations = pre_processing_chat(sample['conversations'])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        # # === 调试打印 ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        self.samples = load_dataset('json', data_files=file_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        chosen = sample['chosen']  # 是一个 list，里面包含若干 {role, content}
        rejected = sample['rejected']  # 同上
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )

        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )
        remove_empty_think = random.random() > 0.2
        chosen_prompt = post_processing_chat(chosen_prompt, remove_empty_think=remove_empty_think)
        rejected_prompt = post_processing_chat(rejected_prompt, remove_empty_think=remove_empty_think)
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    def generate_loss_mask(self, input_ids):
        return build_assistant_mask(
            input_ids, self.bos_id, self.eos_id, max_length=self.max_length, keep_tokens=False
        )


class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024, thinking_ratio=0.5):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # 按概率开启 thinking
        self.samples = load_dataset('json', data_files=jsonl_path, split='train')
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        conversations = pre_processing_chat(conversations)
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True
        )
    def __getitem__(self, index):
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': ""
        }

class AgentRLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self):
        return len(self.samples)

    def parse_conversations(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            messages.append(message)
        return messages[:-1], tools

    def __getitem__(self, index):
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample['conversations'])
        return {'messages': messages, 'tools': tools, 'gt': sample['gt']}


def build_sft_tokens_and_labels(conversations, tokenizer, bos_id, eos_id, max_length):
    conversations = pre_processing_chat(conversations)
    prompt = format_chat_prompt(conversations, tokenizer)
    prompt = post_processing_chat(prompt)
    input_ids = tokenizer(prompt).input_ids[:max_length]
    labels = build_assistant_mask(input_ids, bos_id, eos_id, keep_tokens=True)
    return input_ids, labels


def build_dpo_pair_tensors(chosen, rejected, tokenizer, bos_id, eos_id, seq_len):
    """Encode a chosen/rejected DPO pair into exact (seq_len,) tensors for static XLA execution."""
    enc_len = seq_len + 1
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    remove_empty_think = random.random() > 0.2

    def _encode_side(messages):
        prompt = format_chat_prompt(messages, tokenizer)
        prompt = post_processing_chat(prompt, remove_empty_think=remove_empty_think)
        ids = tokenizer(prompt, add_special_tokens=False).input_ids[:enc_len]
        if len(ids) < enc_len:
            ids = ids + [pad_id] * (enc_len - len(ids))
        mask = build_assistant_mask(ids, bos_id, eos_id, max_length=enc_len, keep_tokens=False)
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        m = torch.tensor(mask[1:], dtype=torch.long)
        return x, y, m

    xc, yc, mc = _encode_side(chosen)
    xr, yr, mr = _encode_side(rejected)
    return {
        "x_chosen": xc,
        "y_chosen": yc,
        "mask_chosen": mc,
        "x_rejected": xr,
        "y_rejected": yr,
        "mask_rejected": mr,
    }


class PackedPretrainDataset(Dataset):
    """Packs JSONL pretraining samples into fixed-length blocks with reset position_ids & segment_ids."""

    def __init__(self, data_path, tokenizer, max_length=2048, max_doc_tokens=None):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_doc_tokens = max_doc_tokens or max_length
        samples = load_dataset('json', data_files=data_path, split='train')

        def _doc_iter():
            bos = tokenizer.bos_token_id
            eos = tokenizer.eos_token_id
            for sample in samples:
                toks = tokenizer(
                    str(sample['text']),
                    add_special_tokens=False,
                    max_length=self.max_doc_tokens - 2,
                    truncation=True,
                ).input_ids
                ids = [bos] + toks + [eos]
                yield ids, list(ids)

        self.blocks = [
            (ids, lbls, pos, seg)
            for ids, lbls, pos, seg, _ in pack_token_stream(
                _doc_iter(),
                seq_len=max_length,
                pad_token_id=tokenizer.pad_token_id,
                vocab_size=len(tokenizer),
            )
        ]

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        ids, lbls, pos, seg = self.blocks[index]
        return (
            torch.from_numpy(ids.astype(np.int64)),
            torch.from_numpy(lbls.astype(np.int64)),
            torch.from_numpy(pos.astype(np.int32)),
            torch.from_numpy(seg.astype(np.int32)),
        )


class PackedSFTDataset(Dataset):
    """Packs JSONL SFT conversations into fixed-length blocks with assistant-only loss & segment isolation."""

    def __init__(self, jsonl_path, tokenizer, max_length=2048):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
        samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

        def _doc_iter():
            for sample in samples:
                yield build_sft_tokens_and_labels(
                    sample['conversations'], tokenizer, bos_id, eos_id, max_length
                )

        self.blocks = [
            (ids, lbls, pos, seg)
            for ids, lbls, pos, seg, _ in pack_token_stream(
                _doc_iter(),
                seq_len=max_length,
                pad_token_id=tokenizer.pad_token_id,
                vocab_size=len(tokenizer),
            )
        ]

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        ids, lbls, pos, seg = self.blocks[index]
        return (
            torch.from_numpy(ids.astype(np.int64)),
            torch.from_numpy(lbls.astype(np.int64)),
            torch.from_numpy(pos.astype(np.int32)),
            torch.from_numpy(seg.astype(np.int32)),
        )


class MemmapPackedDataset(Dataset):
    """Zero-copy memory-mapped dataset produced by scripts/prepare_packed_data.py."""

    def __init__(self, data_dir: str):
        super().__init__()
        self.data_dir = data_dir
        self.meta = load_packed_memmap_meta(data_dir)
        self.num_blocks = int(self.meta["num_blocks"])
        self.seq_len = int(self.meta["seq_len"])
        dtypes = self.meta["dtypes"]
        shape = (self.num_blocks, self.seq_len)
        self._arrays = {
            name: np.memmap(os.path.join(data_dir, f"{name}.bin"), dtype=dtypes[name], mode="r", shape=shape)
            for name in ("input_ids", "labels", "position_ids", "segment_ids")
        }

    def __len__(self):
        return self.num_blocks

    def __getitem__(self, index):
        return (
            torch.from_numpy(np.array(self._arrays["input_ids"][index], dtype=np.int64)),
            torch.from_numpy(np.array(self._arrays["labels"][index], dtype=np.int64)),
            torch.from_numpy(np.array(self._arrays["position_ids"][index], dtype=np.int32)),
            torch.from_numpy(np.array(self._arrays["segment_ids"][index], dtype=np.int32)),
        )


def _iter_normalized_stream(source, stage, text_field="text", hf_split="train", hf_config=None, mix_config=None, seed=42, repeat_exhausted=True, worker_id=0, num_workers=1):
    """Shared raw stream helper for local files, Kaggle dirs, HuggingFace datasets, and weighted mix JSONs."""
    if mix_config is not None or (isinstance(source, str) and is_mix_manifest(source)):
        manifest = mix_config if isinstance(mix_config, dict) else load_mix_manifest(mix_config or source)
        yield from mix_sources_weighted(
            manifest["sources"],
            target_stage=stage,
            seed=seed,
            worker_id=worker_id,
            num_workers=num_workers,
            repeat_exhausted=bool(manifest.get("repeat_exhausted", repeat_exhausted)),
        )
        return

    src_cfg = {
        "path": source,
        "hf_config": hf_config,
        "hf_split": hf_split,
        "text_field": text_field,
    }
    yield from iter_normalized_source(src_cfg, target_stage=stage, worker_id=worker_id, num_workers=num_workers)


class StreamingPackedIterableDataset(IterableDataset):
    """Streaming packed dataset for large Kaggle files, mix manifests, or HuggingFace datasets."""

    def __init__(
        self,
        source,
        tokenizer,
        seq_len=2048,
        stage="pretrain",
        text_field="text",
        hf_split="train",
        hf_config=None,
        max_doc_tokens=None,
        skip_blocks=0,
        mix_config=None,
        seed=42,
        repeat_exhausted=True,
    ):
        super().__init__()
        self.source = source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.stage = stage
        self.text_field = text_field
        self.hf_split = hf_split
        self.hf_config = hf_config
        self.max_doc_tokens = max_doc_tokens or seq_len
        self.skip_blocks = skip_blocks
        self.mix_config = mix_config
        self.seed = seed
        self.repeat_exhausted = repeat_exhausted
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def _raw_stream(self, worker_id: int, num_workers: int):
        yield from _iter_normalized_stream(
            source=self.source,
            stage=self.stage,
            text_field=self.text_field,
            hf_split=self.hf_split,
            hf_config=self.hf_config,
            mix_config=self.mix_config,
            seed=self.seed,
            repeat_exhausted=self.repeat_exhausted,
            worker_id=worker_id,
            num_workers=num_workers,
        )

    def _doc_iter(self, worker_id: int, num_workers: int):
        bos = self.tokenizer.bos_token_id
        eos = self.tokenizer.eos_token_id
        for sample in self._raw_stream(worker_id, num_workers):
            if self.stage == "sft":
                convs = sample.get("conversations")
                if not convs:
                    continue
                yield build_sft_tokens_and_labels(
                    convs, self.tokenizer, self.bos_id, self.eos_id, self.seq_len
                )
            else:
                text = sample.get("text") or sample.get(self.text_field, "")
                if not text:
                    continue
                toks = self.tokenizer(
                    str(text),
                    add_special_tokens=False,
                    max_length=self.max_doc_tokens - 2,
                    truncation=True,
                ).input_ids
                ids = [bos] + toks + [eos]
                yield ids, list(ids)

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1
        skipped = 0
        # Split skip_blocks proportionally across workers when resuming.
        target_skip = (self.skip_blocks + num_workers - 1 - worker_id) // num_workers if self.skip_blocks > 0 else 0
        for ids, lbls, pos, seg, _ in pack_token_stream(
            self._doc_iter(worker_id, num_workers),
            seq_len=self.seq_len,
            pad_token_id=self.tokenizer.pad_token_id,
            vocab_size=len(self.tokenizer),
            drop_remainder=True,
        ):
            if skipped < target_skip:
                skipped += 1
                continue
            yield (
                torch.from_numpy(ids.astype(np.int64)),
                torch.from_numpy(lbls.astype(np.int64)),
                torch.from_numpy(pos.astype(np.int32)),
                torch.from_numpy(seg.astype(np.int32)),
            )


class NormalizedDPODataset(Dataset):
    """Map-style normalized preference dataset yielding static-shape (seq_len,) DPO pairs."""

    def __init__(self, source, tokenizer, seq_len=2048):
        super().__init__()
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        src_cfg = {"path": source}
        self.samples = list(iter_normalized_source(src_cfg, target_stage="dpo"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        return build_dpo_pair_tensors(
            sample["chosen"], sample["rejected"], self.tokenizer, self.bos_id, self.eos_id, self.seq_len
        )


class StreamingDPODataset(IterableDataset):
    """Streaming preference dataset for HuggingFace, mix manifests, or large Kaggle preference files."""

    def __init__(
        self,
        source,
        tokenizer,
        seq_len=2048,
        hf_split="train",
        hf_config=None,
        skip_samples=0,
        mix_config=None,
        seed=42,
        repeat_exhausted=True,
    ):
        super().__init__()
        self.source = source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.hf_split = hf_split
        self.hf_config = hf_config
        self.skip_samples = skip_samples
        self.mix_config = mix_config
        self.seed = seed
        self.repeat_exhausted = repeat_exhausted
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1
        skipped = 0
        target_skip = (self.skip_samples + num_workers - 1 - worker_id) // num_workers if self.skip_samples > 0 else 0

        for sample in _iter_normalized_stream(
            source=self.source,
            stage="dpo",
            hf_split=self.hf_split,
            hf_config=self.hf_config,
            mix_config=self.mix_config,
            seed=self.seed,
            repeat_exhausted=self.repeat_exhausted,
            worker_id=worker_id,
            num_workers=num_workers,
        ):
            chosen, rejected = sample.get("chosen"), sample.get("rejected")
            if not chosen or not rejected:
                continue
            pair = build_dpo_pair_tensors(
                chosen, rejected, self.tokenizer, self.bos_id, self.eos_id, self.seq_len
            )
            if pair["mask_chosen"].sum() == 0 and pair["mask_rejected"].sum() == 0:
                continue
            if skipped < target_skip:
                skipped += 1
                continue
            yield pair


if __name__ == "__main__":
    pass
