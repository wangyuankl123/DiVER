# MixLoRA pipeline

This directory contains the MixLoRA experiment pipeline in **DiVER**. It extends the local MoE-PEFT implementation with DiVER regularization. The instructions below describe the code distributed here.

## Scope and implementation

The regularized path is the LLaMA decoder with `routing_strategy: "mixlora"` (the `MixtralSparseMoe` class). Use the `mixlora` template with a LLaMA base model for this pipeline.

| File | Role |
| --- | --- |
| `moe_peft/adapters/mixlora/model.py` | Computes a shared low-rank projection, per-expert principal directions, sign alignment and exponential moving averages of proxy directions. |
| `moe_peft/adapters/mutual_coherence_loss.py` | Computes the mean absolute off-diagonal cosine similarity between expert proxies and sums it over layers. |
| `moe_peft/common/feed_forward.py` | Passes expert proxies through the feed-forward interface. |
| `moe_peft/models/modeling_llama.py` | Passes the proxies through the LLaMA decoder. |
| `moe_peft/model.py` | Adds coherence regularization to the existing router auxiliary loss. |
| `moe_peft/trainer.py` | Optimizes the task loss together with auxiliary losses and saves adapters. |

The existing implementation fixes the proxy rank at 16, EMA coefficient at 0.9, coherence coefficient at `0.01`, and normalization epsilon at `1e-6`. These values are in Python source, rather than command-line options. The LoRA adapter rank (`r` in the JSON template) is a separate setting. The proxy history is maintained in memory and is not included in the adapter checkpoint.

## Environment

Use Python 3.10 or 3.11 and a PyTorch installation appropriate for your hardware. The commands below use Bash on Linux or WSL. For native Windows Python in Git Bash, activate the environment with `source .venv/Scripts/activate`; other shells require their own environment-variable syntax and line continuations.

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The supplied dependency constraints include `torch>=2.4.0,<2.6.0`, `transformers>=4.44.0,<4.47.0`, `mixlora>=0.2.2,<0.3.0` and `peft==0.11.1`. Dataset, metric and several other dependencies are unpinned, so this is not a locked record of the original training environment. Run the local scripts from this directory to use the modified `moe_peft` package.

The examples use eager attention and full precision. NVIDIA GPU memory requirements depend on the base model and batch sizes; reduce `--micro_batch_size` in the `launch.py gen` command as needed. `--bf16` may be added to the training command on compatible hardware. Flash attention and quantization require the additional dependencies described in [Install.md](Install.md) and are not required by the examples.

## Models and dataset

Supply a Hugging Face LLaMA model identifier or a local model directory, including its tokenizer. No pretrained model weights, trained adapters or benchmark datasets are included. Obtain access to any gated model separately and follow the model and dataset licenses.

```bash
export BASE_MODEL="path/to/your/llama-model"
```

Built-in commonsense task identifiers and the dataset names used by `moe_peft/tasks/qa_tasks.py` include:

| Task | Dataset | Evaluation split |
| --- | --- | --- |
| `arc-c` | `allenai/ai2_arc`, `ARC-Challenge` | test |
| `arc-e` | `allenai/ai2_arc`, `ARC-Easy` | test |
| `boolq` | `google/boolq` | validation |
| `obqa` | `allenai/openbookqa`, `main` | test |
| `piqa` | `piqa` | validation |
| `siqa` | `social_i_qa` | validation |
| `hellaswag` | `Rowan/hellaswag` | validation |
| `winogrande` | `winogrande`, `winogrande_debiased` | validation |
| `csqa` | `tau/commonsense_qa` | validation |

These loaders use each dataset's training split for training. They download data through Hugging Face Datasets unless a compatible local dataset path is supplied. The code retains older dataset-loading interfaces, including `trust_remote_code=True`; compatibility depends on the installed `datasets` version and the availability of the named datasets. `python launch.py avail` lists all registered task identifiers. The table reports loader behavior, rather than a claim that every listed task was used in the manuscript.

For offline use, pass `--data_path path/to/local/dataset` to `launch.py gen` and to `evaluator.py` as appropriate. The local data must have the structure expected by the selected task loader. Metrics are loaded through Hugging Face Evaluate; `MOE_PEFT_METRIC_PATH` can point to a local directory containing metric implementations.

## Training

Generate an ARC-Challenge configuration and train one adapter:

```bash
python launch.py gen \
  --template mixlora \
  --tasks arc-c \
  --file_name arc_c_config.json \
  --batch_size 16 \
  --micro_batch_size 8 \
  --num_epochs 2

python moe_peft.py \
  --base_model "$BASE_MODEL" \
  --config arc_c_config.json \
  --attn_impl eager \
  --seed 42 \
  --dir outputs \
  --log_file train.log
```

`launch.py gen` creates the JSON configuration; it must be run before training. The `mixlora` template sets eight experts, top-2 routing, LoRA rank 16, alpha 32, dropout 0.05, learning rate `2e-4`, sequence cutoff 512 and checkpoint interval 1,000 steps. The generated adapter name for this example is `arc_c_0`. Review the generated JSON for the configuration you intend to run. These are example/template settings, not a complete per-experiment configuration archive.

Change `--tasks` and the configuration filename to run another task. A custom instruction-tuning JSON/JSONL dataset can be passed as `--tasks path/to/data.json`; its records use `instruction`, optional `input` and `output` fields. Such data uses the inherited causal-language-model path and does not provide a built-in task evaluation split.

## Evaluation

Evaluate the saved adapter on the same task:

```bash
python evaluator.py \
  --base_model "$BASE_MODEL" \
  --task_name arc-c \
  --lora_weights outputs/arc_c_0 \
  --lora_only=True \
  --load_16bit=False \
  --batch_size 16 \
  --save_file arc_c_metrics.json
```

`--lora_only=True` evaluates only the supplied adapter. `--load_16bit=False` uses full precision; the inherited evaluator otherwise loads the base model in BF16. Evaluation uses the task's accuracy metric and scores the answer labels defined by its loader. The JSON output records the adapter, task, evaluation time and computed metrics.

## Outputs

- `arc_c_config.json`: generated training settings.
- `outputs/arc_c_0/adapter_model.bin` and `adapter_config.json`: final adapter weights and configuration.
- `outputs/arc_c_0/arc_c_0_<step>/`: intermediate checkpoints at the configured save interval.
- `train.log`: the log requested by `--log_file`.
- `arc_c_metrics.json`: evaluation metrics requested by `--save_file`.
- `outputs/moe_peft_train_<timestamp>.json`: training-time and final evaluation results for registered tasks. The trainer also evaluates these tasks at the end of training when periodic evaluation is disabled.

Adapter checkpoints do not include the base model, optimizer state or the in-memory proxy history, so loading an adapter is not a full-state continuation of an earlier training run. Keep original run configurations, dependency versions and random seeds alongside results when conducting new experiments.