import os
import sys
import json
import argparse

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, merge_lora

warnings.filterwarnings('ignore', category=UserWarning)


def convert_torch2transformers_minimind(torch_path, transformers_path, lm_config, dtype=torch.float16):
    """将PyTorch MiniMind权重转换为HuggingFace Transformers-MiniMind格式

    Args:
        torch_path: 输入的.pth权重文件路径
        transformers_path: 输出的Transformers格式目录
        lm_config: MiniMindConfig配置
        dtype: 保存精度
    """
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    lm_model = MiniMindForCausalLM(lm_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    lm_model = lm_model.to(dtype)  # 转换模型权重精度
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    lm_model.save_pretrained(transformers_path, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    tokenizer.save_pretrained(transformers_path)
    # ======= transformers-5.0的兼容低版本写法 =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"模型已保存为 Transformers-MiniMind 格式: {transformers_path}")


# QwenForCausalLM/LlamaForCausalLM结构兼容生态
def convert_torch2transformers(torch_path, transformers_path, lm_config, dtype=torch.float16):
    """将PyTorch MiniMind权重转换为Qwen3/Qwen3Moe Transformers格式

    Args:
        torch_path: 输入的.pth权重文件路径
        transformers_path: 输出的Transformers格式目录
        lm_config: MiniMindConfig配置
        dtype: 保存精度
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(torch_path, map_location=device)
    common_config = {
        "vocab_size": lm_config.vocab_size,
        "hidden_size": lm_config.hidden_size,
        "intermediate_size": lm_config.intermediate_size,
        "num_hidden_layers": lm_config.num_hidden_layers,
        "num_attention_heads": lm_config.num_attention_heads,
        "num_key_value_heads": lm_config.num_key_value_heads,
        "head_dim": lm_config.hidden_size // lm_config.num_attention_heads,
        "max_position_embeddings": lm_config.max_position_embeddings,
        "rms_norm_eps": lm_config.rms_norm_eps,
        "rope_theta": lm_config.rope_theta,
        "tie_word_embeddings": lm_config.tie_word_embeddings
    }
    if not lm_config.use_moe:
        qwen_config = Qwen3Config(
            **common_config,
            use_sliding_window=False,
            sliding_window=None
        )
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=lm_config.num_experts,
            num_experts_per_tok=lm_config.num_experts_per_tok,
            moe_intermediate_size=lm_config.moe_intermediate_size,
            norm_topk_prob=lm_config.norm_topk_prob
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        # ======= transformers-5.0的兼容低版本写法 =======
        if int(transformers.__version__.split('.')[0]) >= 5:
            new_sd = {k: v for k, v in state_dict.items() if 'experts.' not in k or 'gate.weight' in k}
            for l in range(lm_config.num_hidden_layers):
                p = f'model.layers.{l}.mlp.experts'
                new_sd[f'{p}.gate_up_proj'] = torch.cat([torch.stack([state_dict[f'{p}.{e}.gate_proj.weight'] for e in range(lm_config.num_experts)]), torch.stack([state_dict[f'{p}.{e}.up_proj.weight'] for e in range(lm_config.num_experts)])], dim=1)
                new_sd[f'{p}.down_proj'] = torch.stack([state_dict[f'{p}.{e}.down_proj.weight'] for e in range(lm_config.num_experts)])
            state_dict = new_sd

    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(dtype)  # 转换模型权重精度
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f'模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)')
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    tokenizer.save_pretrained(transformers_path)

    # ======= transformers-5.0的兼容低版本写法 =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"模型已保存为 Transformers 格式: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, torch_path)
    print(f"模型已保存为 PyTorch 格式: {torch_path}")


def convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm_model = MiniMindForCausalLM(lm_config).to(device)
    state_dict = torch.load(base_torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA 已合并并保存为基模结构 PyTorch 格式: {merged_torch_path}")


def convert_jinja_to_json(jinja_path):
    with open(jinja_path, 'r') as f: template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path, output_path):
    with open(json_file_path, 'r') as f: config = json.load(f)
    template = config['chat_template']
    with open(output_path, 'w') as f: f.write(template)
    print(f"模板已保存为 jinja 文件: {output_path}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="MiniMind 模型权重转换工具 (PyTorch <-> HuggingFace)",
        formatter_class=argparse.RawTextHelpFormatter
    )
    # ===== 必填参数（必须指定）=====
    parser.add_argument('--torch_path', type=str, default=None,
                        help="输入的PyTorch权重文件路径(.pth)。\n"
                             "示例: --torch_path checkpoints/full_sft_768.pth")
    parser.add_argument('--transformers_path', type=str, default=None,
                        help="输出的HuggingFace Transformers目录路径。\n"
                             "示例: --transformers_path converted/minimind-3")
    # ===== 模型结构参数（与训练时保持一致）=====
    parser.add_argument('--hidden_size', type=int, default=768,
                        help="隐藏层维度 (默认 768，与原 MiniMind-3 一致)")
    parser.add_argument('--num_hidden_layers', type=int, default=8,
                        help="隐藏层数量 (默认 8，与原 MiniMind-3 一致)")
    parser.add_argument('--max_seq_len', type=int, default=8192,
                        help="最大序列长度 (默认 8192)")
    parser.add_argument('--use_moe', type=int, default=0, choices=[0, 1],
                        help="是否使用MoE架构 (0=Dense, 1=MoE; 转换 MoE 模型时必须设 1)")
    parser.add_argument('--num_experts', type=int, default=4,
                        help="MoE 专家数量 (默认 4，与原 MiniMind-3-moe 一致)")
    parser.add_argument('--num_experts_per_tok', type=int, default=1,
                        help="MoE 每 token 激活的专家数 (默认 1，与原 MiniMind-3-moe 一致)")
    # ===== 转换模式 =====
    parser.add_argument('--mode', type=str, default='qwen',
                        choices=['minimind', 'qwen'],
                        help="输出格式:\n"
                             "  minimind  - 原生 MiniMind 格式 (需配合 lm_eval 的 --trust_remote_code)\n"
                             "  qwen      - 标准 Qwen3/Qwen3MoE 格式 (生态兼容，lm_eval 可直接加载)")
    # ===== 数据类型 =====
    parser.add_argument('--dtype', type=str, default='float16',
                        choices=['float16', 'float32', 'bfloat16'],
                        help="保存精度 (默认 float16，省显存)")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # ========== 1. 构建 MiniMindConfig ==========
    lm_config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        max_seq_len=args.max_seq_len,
        use_moe=bool(args.use_moe)
    )
    if args.use_moe:
        lm_config.num_experts = args.num_experts
        lm_config.num_experts_per_tok = args.num_experts_per_tok

    # ========== 2. 决定输入/输出路径 ==========
    moe_suffix = '_moe' if args.use_moe else ''
    if args.torch_path is None:
        # 未指定 --torch_path 时，回退到默认路径
        torch_path = f"../out/full_sft_{args.hidden_size}{moe_suffix}.pth"
        print(f"⚠️  未指定 --torch_path，使用默认: {torch_path}")
    else:
        torch_path = args.torch_path

    if args.transformers_path is None:
        # 未指定 --transformers_path 时，根据模型维度与 MoE 自动命名
        transformers_path = f'../minimind-3{moe_suffix}'
        print(f"⚠️  未指定 --transformers_path，使用默认: {transformers_path}")
    else:
        transformers_path = args.transformers_path

    # ========== 3. 检查输入文件存在性 ==========
    if not os.path.exists(torch_path):
        print(f"❌ 错误: 输入权重文件不存在: {torch_path}")
        print(f"   请检查路径是否正确，或使用 --torch_path 指定有效路径")
        sys.exit(1)

    # ========== 4. 创建输出目录 ==========
    out_dir = os.path.dirname(transformers_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print(f"📥 输入权重: {torch_path}")
    print(f"📤 输出目录: {transformers_path}")
    print(f"🏗️  模型配置: hidden_size={args.hidden_size}, num_layers={args.num_hidden_layers}, "
          f"use_moe={args.use_moe}, "
          f"{f'num_experts={args.num_experts}, num_experts_per_tok={args.num_experts_per_tok}' if args.use_moe else 'Dense'}")
    print(f"🔧 转换模式: {args.mode}")
    print(f"💾  保存精度: {args.dtype}")
    print("=" * 70)

    # ========== 5. 执行转换 ==========
    dtype_map = {'float16': torch.float16, 'float32': torch.float32, 'bfloat16': torch.bfloat16}
    save_dtype = dtype_map[args.dtype]

    if args.mode == 'minimind':
        convert_torch2transformers_minimind(torch_path, transformers_path, lm_config, dtype=save_dtype)
    else:  # qwen
        convert_torch2transformers(torch_path, transformers_path, lm_config, dtype=save_dtype)

    print("\n" + "=" * 70)
    print(f"✅ 转换完成！")
    print(f"   下一步可以使用以下命令评测:")
    print(f"   lm_eval --model hf \\")
    print(f"     --model_args pretrained=\"{transformers_path}\",dtype=auto \\")
    print(f"     --tasks ceval-valid,cmmlu,arc_easy,piqa,openbookqa,hellaswag,social_iqa \\")
    print(f"     --batch_size 16 --device cuda --trust_remote_code --apply_chat_template")
    print("=" * 70)
