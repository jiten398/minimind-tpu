import os
import time
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params, add_model_args, build_config_from_args
warnings.filterwarnings('ignore')

def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    is_hf_dir = os.path.exists(os.path.join(args.load_from, "config.json"))
    if not is_hf_dir:
        lm_config = build_config_from_args(args)
        if args.vocab_size is None:
            lm_config.vocab_size = len(tokenizer)
        lm_config.inference_rope_scaling = args.inference_rope_scaling
        model = MiniMindForCausalLM(lm_config)
        moe_suffix = '_moe' if lm_config.use_moe else ''
        ckp = f'./{args.save_dir}/{args.weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
        if args.lora_weight != 'None':
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, f'./{args.save_dir}/{args.lora_weight}_{lm_config.hidden_size}{moe_suffix}.pth')
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer

def main():
    parser = argparse.ArgumentParser(description="MiniMind模型推理与对话")
    add_model_args(parser)
    parser.add_argument('--load_from', default='model', type=str, help="模型加载路径（tokenizer目录=原生torch权重，含config.json=transformers格式或minimind-tpu-instruct目录）")
    parser.add_argument('--save_dir', default='out', type=str, help="模型权重目录")
    parser.add_argument('--weight', default='full_sft', type=str, help="权重名称前缀（pretrain, full_sft, dpo, minimind_tpu_instruct, reason, ppo_actor, grpo, spo）")
    parser.add_argument('--prompt_suite', default='multilingual', choices=['multilingual', 'zh', 'en', 'hi', 'or'], help="自动评测提示词集合")
    parser.add_argument('--system_prompt', default='You are minimind-tpu-instruct, a helpful multilingual AI assistant skilled in English, Hindi, Odia, Coding, Physics, Science, and General Knowledge.', type=str, help="系统提示词（留空则不注入system）")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA权重名称（None表示不使用，可选：lora_identity, lora_medical）")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank，需与训练时一致（默认16）")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="启用RoPE位置编码外推（4倍，仅解决位置编码问题）")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="最大生成长度（注意：并非模型实际长文本能力）")
    parser.add_argument('--temperature', default=0.85, type=float, help="生成温度，控制随机性（0-1，越大越随机）")
    parser.add_argument('--top_p', default=0.95, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument('--open_thinking', default=0, type=int, help="是否开启自适应思考（0=否，1=是）")
    parser.add_argument('--historys', default=0, type=int, help="携带历史对话轮数（需为偶数，0表示不携带历史）")
    parser.add_argument('--show_speed', default=1, type=int, help="显示decode速度（tokens/s）")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    args = parser.parse_args()
    
    prompt_suites = {
        'multilingual': [
            'Introduce yourself and explain what tasks you can help with in English.',
            'Write a clean Python function to check whether an integer is prime, with a short example.',
            "Explain Newton's second law of motion (F = ma) with a clear step-by-step physics example.",
            'प्रकाश संश्लेषण (Photosynthesis) क्या है? सरल हिंदी में समझाइए।',
            'ନିଉଟନଙ୍କ ଗତିର ଦ୍ୱିତୀୟ ନିୟମ ଓଡ଼ିଆରେ ସରଳ ଭାବେ ବୁଝାନ୍ତୁ।',
            'What are the largest planet in our solar system and the chemical symbol for gold?',
        ],
        'en': [
            'Introduce yourself and list your core strengths.',
            'Write a Python binary search implementation and state its time complexity.',
            'Why does ice float on water? Explain the physics briefly.',
            'What causes seasons on Earth?',
        ],
        'hi': [
            'आप कौन हैं और आप किन विषयों में मदद कर सकते हैं?',
            'प्रकाश संश्लेषण (Photosynthesis) की प्रक्रिया को सरल हिंदी में समझाइए।',
            'पायथन (Python) में फिबोनाची श्रृंखला निकालने का फ़ंक्शन लिखिए।',
        ],
        'or': [
            'ଆପଣ କିଏ ଏବଂ କେଉଁ ବିଷୟରେ ସାହାଯ୍ୟ କରିପାରିବେ?',
            'ନିଉଟନଙ୍କ ଗତିର ଦ୍ୱିତୀୟ ନିୟମ ଓଡ଼ିଆରେ ସରଳ ଭାବେ ବୁଝାନ୍ତୁ।',
            'ଫୋଟୋସିନ୍ଥେସିସ୍ (ଆଲୋକ ସଂଶ୍ଳେଷଣ) କଣ?',
        ],
        'zh': [
            '你有什么特长？',
            '为什么天空是蓝色的',
            '请用Python写一个计算斐波那契数列的函数',
            '解释一下"光合作用"的基本过程',
            '如果明天下雨，我应该如何出门',
            '比较一下猫和狗作为宠物的优缺点',
            '解释什么是机器学习',
            '推荐一些中国的美食',
        ],
    }
    prompts = prompt_suites[args.prompt_suite]
    
    conversation = []
    model, tokenizer = init_model(args)
    input_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('💬: '), '')
    for prompt in prompt_iter:
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0: print(f'💬: {prompt}')
        conversation = conversation[-args.historys:] if args.historys else []
        if not conversation and args.system_prompt and 'pretrain' not in args.weight:
            conversation.append({"role": "system", "content": args.system_prompt})
        conversation.append({"role": "user", "content": prompt})
        if 'pretrain' in args.weight:
            inputs = tokenizer.bos_token + prompt
        else:
            inputs = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
        
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        print('🧠: ', end='')
        st = time.time()
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1
        )
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
        print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n\n') if args.show_speed else print('\n\n')

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()