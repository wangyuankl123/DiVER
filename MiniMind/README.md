# MiniMind pipeline

This directory adapts [MiniMind](https://github.com/jingyaogong/minimind) for DiVER regularization of sparse MoE experts. It contains the supplied implementation, tokenizer, training entry points, and interactive generation tools. Dataset files, trained checkpoints, and the manuscript's quantitative benchmark results are not bundled.

## Implementation

| File | Role |
| --- | --- |
| `model/model_minimind.py` | `MOEFeedForward` collects routed expert outputs, computes a shared low-rank projection and per-expert principal directions, and maintains detached moving-average proxy directions. `MiniMindForCausalLM` stores the summed regularizer as `_last_mc_loss`. |
| `model/mutual_coherence_loss.py` | Normalizes expert proxies and penalizes absolute off-diagonal cosine similarities. The MoE module uses the mean reduction. |
| `trainer/train_pretrain.py` | Adds coherence loss to language-model and router auxiliary losses. |
| `trainer/train_full_sft.py` | Adds the same regularizer during full supervised fine-tuning. |
| `trainer/train_lora.py` | Adds the regularizer while optimizing LoRA parameters. |
| `trainer/train_dpo.py` | Adds the regularizer to the DPO objective. |
| `trainer/train_distillation.py` | Adds the regularizer to the student CE branch when the student uses MoE. |
| `dataset/lm_dataset.py` | JSON/JSONL dataset loading, tokenization, and label construction. |
| `eval_llm.py` | Interactive or built-in-prompt text generation from a checkpoint. |

The current defaults are four experts with top-1 routing, projection rank `16`, proxy momentum `0.9`, and mean absolute pairwise coherence. Rank and momentum are read from `MiniMindConfig` attributes `lmc_rank` and `proxy_beta`; the training CLIs do not expose them. The reduction and coefficient are set in `MOEFeedForward.__init__`.

Regularization runs only while the model is in training mode. Dense runs (`--use_moe 0`, the CLI default) do not use it. The inherited PPO, GRPO, and agent trainers are also present, but their objectives do not add `_last_mc_loss`; the regularized training entry points are the five listed above.

## Environment

Use a separate environment for this pipeline; the three pipelines have different dependency lists. Install a PyTorch build suited to the target machine, then install the supplied dependencies from this directory:

```sh
python -m pip install -r requirements.txt
```

## Data

Place data files in `dataset/` or pass their paths with `--data_path`. The included `model/tokenizer.json` and `model/tokenizer_config.json` are used by the training helpers. The training examples below assume the default filenames; acquire or prepare those files separately.

Pretraining expects one JSON object per line with a `text` field:

```json
{"text": "A training document."}
```

Full SFT and LoRA training expect `conversations`, a list of chat messages:

```json
{"conversations": [{"role": "user", "content": "What is a mixture of experts?"}, {"role": "assistant", "content": "A model that routes inputs to selected expert networks."}]}
```

The SFT loader also declares optional message fields `reasoning_content`, `tools`, and `tool_calls`. When supplied, `tools` and `tool_calls` are JSON-encoded strings; the loader decodes them before applying the tokenizer's chat template. SFT labels supervise assistant spans and ignore other tokens with `-100`.

DPO expects `chosen` and `rejected`, each a list of chat messages:

```json
{"chosen": [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "Hello!"}], "rejected": [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "Goodbye."}]}
```

Use data only under its applicable terms. No training corpus is redistributed here.

## Training

Start in the `MiniMind` directory, then change to `trainer/`. This working directory matters: tokenizer, initial-weight, dataset, and resume-checkpoint paths are relative to it.

```sh
cd trainer
python train_pretrain.py --use_moe 1 --hidden_size 768 --num_hidden_layers 8 --data_path ../dataset/pretrain_t2t_mini.jsonl --from_weight none --save_dir ../out --save_weight pretrain
python train_full_sft.py --use_moe 1 --hidden_size 768 --num_hidden_layers 8 --data_path ../dataset/sft_t2t_mini.jsonl --from_weight pretrain --save_dir ../out --save_weight full_sft
```

The second command loads `out/pretrain_768_moe.pth`, produced by the first. Match architecture arguments when loading a checkpoint. Adjust `--batch_size`, `--max_seq_len`, `--accumulation_steps`, `--epochs`, `--learning_rate`, `--device`, and `--dtype` to the experiment and available hardware. Use `--help` on an entry point to inspect its complete argument list.

Optional LoRA fine-tuning and DPO commands, also from `trainer/`, require the full-SFT checkpoint and the indicated datasets:

```sh
python train_lora.py --use_moe 1 --hidden_size 768 --num_hidden_layers 8 --from_weight full_sft --data_path ../dataset/lora_medical.jsonl --lora_name lora_medical
python train_dpo.py --use_moe 1 --hidden_size 768 --num_hidden_layers 8 --from_weight full_sft --data_path ../dataset/dpo.jsonl --save_weight dpo
```

For multi-GPU pretraining, replace the Python launcher with `torchrun`, for example:

```sh
torchrun --standalone --nproc_per_node=2 train_pretrain.py --use_moe 1 --data_path ../dataset/pretrain_t2t_mini.jsonl --from_weight none
```

`--from_resume 1` looks for resume state under `checkpoints/`. `--use_wandb` enables the trainer's optional SwanLab integration; logging is local unless this flag is supplied. The coherence proxy history is a detached Python attribute and is not part of the saved model state, so resuming does not restore that history.

## Outputs and generation

The following output paths are relative to the `MiniMind/` root. When training from `trainer/`, the default `--save_dir ../out` writes full model weights to `out/<prefix>_<hidden_size>_moe.pth`, such as `out/full_sft_768_moe.pth`. The helper's `../checkpoints` path writes resume files and a model-state copy to `checkpoints/`; the resume filename ends in `_resume.pth`. LoRA training writes adapter weights to `out/<lora_name>_<hidden_size>_moe.pth`.

From `MiniMind/`, run generation with the full-SFT checkpoint:

```sh
python eval_llm.py --load_from model --save_dir out --weight full_sft --hidden_size 768 --num_hidden_layers 8 --use_moe 1 --max_new_tokens 256
```

Choose `0` at the prompt to generate replies for the built-in prompts or `1` to enter prompts interactively. Use `--weight pretrain` or `--weight dpo` to select another compatible full-model checkpoint. This script reports generated text and optional generation speed; it does not compute the manuscript's benchmark tables. No dedicated runner for those quantitative benchmarks is included in this directory.

The inherited LoRA loading path in `eval_llm.py` expects an adapter filename without the `_moe` suffix written by MoE LoRA training. The commands above therefore demonstrate full-model checkpoint generation. The supplied implementation has been preserved, including this filename mismatch.
