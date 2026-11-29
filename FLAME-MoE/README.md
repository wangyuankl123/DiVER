# FLAME-MoE pipeline

This directory contains the FLAME-MoE pretraining pipeline with DiVER regularization integrated into its vendored Megatron-LM implementation. It is one of the pipelines in [DiVER](../README.md). The documentation describes the supplied implementation and its available workflows.

## Layout and integration

| Location | Purpose |
| --- | --- |
| `configs/model/flame-moe.sh` | Model arguments and environment-variable controls for regularization |
| `configs/train/flame-moe.sh` | Distributed training and optimizer arguments |
| `scripts/release/flame-moe-*.sh` | Model-size presets that submit SLURM training jobs |
| `scripts/training/` | Cloud dataset staging, training, and checkpoint synchronization |
| `scripts/dataset/` | Upstream cluster-specific download/tokenization templates |
| `scripts/evaluate.sh` | Upstream evaluation template |
| `Megatron-LM/megatron/core/transformer/moe/mutual_coherence.py` | Shared projection basis, expert proxy directions, history buffers, and coherence loss |
| `Megatron-LM/megatron/core/transformer/moe/moe_layer.py` | Applies the regularizer to routed expert outputs during training |
| `Megatron-LM/megatron/core/transformer/transformer_config.py` | Regularizer configuration and validation |
| `Megatron-LM/megatron/training/arguments.py` | Command-line options |

The regularizer samples a bounded number of routed outputs per expert, builds a shared low-rank basis across the expert-parallel group, extracts expert directions using SVD, and combines current directions with historical directions. Its penalty reduces absolute off-diagonal cosine similarities using either their mean or maximum. Shared experts are excluded. A positive loss coefficient creates the regularizer; the default coefficient is zero. The shared basis and history are registered buffers in the model state. The auxiliary loss is attached through `MoEAuxLossAutoScaler`; the raw coherence is submitted to the auxiliary-loss tracker as `lmc_loss`.

## Environment

The provided environment template is `scripts/miscellaneous/install.sh`. It specifies Linux, Bash, Conda with Python 3.10, PyTorch 2.6.0 with CUDA 12.4, torchvision 0.21.0, torchaudio 2.6.0, NumPy 1.26.4, the bundled Megatron requirements, and source builds of Apex and Transformer Engine. A compatible NVIDIA GPU, CUDA build toolchain, and C++ compiler are needed. Distributed launch uses `torchrun`; the supplied orchestration scripts additionally require SLURM, Google Cloud CLI, and cluster-specific storage configuration. The dataset-download template also invokes AWS CLI.

From this directory, after adapting the resource directives in the installation template to your cluster:

```bash
mkdir -p logs
sbatch scripts/miscellaneous/install.sh
```

For evaluation, activate the same environment and install the bundled harness:

```bash
python -m pip install -e ./lm-evaluation-harness
```

The supplied Megatron requirements leave `torch` unpinned; the installation script supplies the version above. These are the recorded setup choices, not a fully locked dependency environment. GPU installation and training were not re-executed as part of preparing this release.

## Data

The tokenizer and model presets use `EleutherAI/pythia-12b` through Megatron's `HuggingFaceTokenizer`. The tokenizer files must be downloadable or available in the local Hugging Face cache. An input file for the preprocessing tool can contain one JSON object per line with a `text` field:

```json
{"text": "A training document."}
{"text": "Another training document."}
```

For an input file at `data/train.jsonl`, run the actual preprocessing entry point from this directory:

```bash
python Megatron-LM/tools/preprocess_data.py \
  --input data/train.jsonl \
  --output-prefix data/train \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model EleutherAI/pythia-12b \
  --append-eod \
  --workers 8
```

This creates indexed dataset pairs such as `data/train_text_document.bin` and `data/train_text_document.idx`. Training receives the shared prefix without the extension. The supplied launcher discovers `.bin` files in `$SSD_DATASET`, assigns equal dataset weights, uses sequence length 2048, and splits the dataset as `90,5,5` for training, validation, and test.

The cluster templates `scripts/dataset/download.sh` and `scripts/dataset/tokenize.sh` additionally expect private `devconfig.sh` and `devsecret.sh` files, plus storage and tokenizer environment variables. Those files are absent from this release. Configure those templates before submitting them; they are not standalone download commands. Dataset redistribution and credentials are not included.

## Training with the supplied SLURM launchers

Run all commands from this directory. Before submitting a training job:

1. Adapt `scripts/config.sh` to your Conda installation and your own cloud dataset/checkpoint locations. The current bucket is an upstream example.
2. Create an untracked local `scripts/secret.sh` if needed by your credential setup. The launcher sources this file; it can be empty when authentication is already configured externally. Keep credentials outside version control.
3. Adapt the partition, QoS, GPU count, CPU count, memory, and node count in the SLURM scripts to your cluster. The supplied release presets request four nodes with eight GPUs per node.
4. Upload the tokenized `.bin` and `.idx` pairs to the directory selected by `TRAIN_DATASET`, or adapt the data-staging stage to your own storage.

For example, the following selects the supplied 38M preset and enables the regularizer. Replace the example cloud paths and W&B values with your own configuration before use:

```bash
export TRAIN_DATASET="gs://YOUR_BUCKET/tokenized/EleutherAI/pythia-12b"
export TRAIN_WEIGHTS="gs://YOUR_BUCKET/checkpoints/flame-moe-38m/example-run"
export WANDB_ENTITY="YOUR_WANDB_ENTITY"
export WANDB_PROJECT="moe-coherence"
export MOE_LMC_LOSS_COEFF=0.01
export MOE_LMC_RANK=16
export MOE_LMC_BETA=0.9
export MOE_LMC_REDUCTION=mean
export MOE_LMC_CENTERING=none
export MOE_LMC_MAX_SAMPLES_PER_EXPERT=128
export MOE_LMC_BASIS_UPDATE_INTERVAL=16
mkdir -p logs/flame-moe-38m
bash scripts/release/flame-moe-38m.sh
```

The coefficient in this example enables the implementation. Set `MOE_LMC_LOSS_COEFF=0.0` to disable this regularizer. Other supplied model presets include 98M, 115M, 290M, 419M, 721M, and 1.7B launch scripts. Create the matching `logs/<job-name>/` directory before submitting a different preset, as SLURM writes the job log there.

| Environment variable | Megatron argument | Default | Allowed values or meaning |
| --- | --- | --- | --- |
| `MOE_LMC_LOSS_COEFF` | `--moe-lmc-loss-coeff` | `0.0` | Nonnegative; positive enables the regularizer |
| `MOE_LMC_RANK` | `--moe-lmc-rank` | `16` | Positive; internally capped by hidden size |
| `MOE_LMC_BETA` | `--moe-lmc-beta` | `0.9` | EMA coefficient in `[0, 1)` |
| `MOE_LMC_REDUCTION` | `--moe-lmc-reduction` | `mean` | `mean` or `max` |
| `MOE_LMC_CENTERING` | `--moe-lmc-centering` | `none` | `none`, `global`, `expert`, or `both` |
| `MOE_LMC_MAX_SAMPLES_PER_EXPERT` | `--moe-lmc-max-samples-per-expert` | `128` | Positive maximum sampled outputs per expert |
| `MOE_LMC_BASIS_UPDATE_INTERVAL` | `--moe-lmc-basis-update-interval` | `16` | Positive interval counted in gradient-enabled forwards |

Training logs are written under `logs/`. Checkpoints, TensorBoard data, and W&B run files use `$SSD_WEIGHTS`; the training script synchronizes that directory to `$TRAIN_WEIGHTS` every 15 minutes and after completion. `$SSD_WEIGHTS` is also the resume/load directory, but the supplied staging stage only downloads the dataset. To resume a run, stage the checkpoint files in the selected load directory before launch.

The supplied `gpt_dataset.py` unconditionally rebuilds dataset indices instead of using the baseline cache/rank gate. This behavior is retained. Review the cache destination and concurrent writers before running a distributed job.

## Evaluation

Evaluation uses the bundled harness's `megatron_lm` backend. Match the training model architecture and checkpoint format. For a local copy of a checkpoint from the 38M preset, the following runs the two task groups sequentially on one GPU. Replace the checkpoint path and iteration with the checkpoint you want to evaluate. This example uses the regularizer settings shown above; match all `MOE_LMC_*` values to the training run when loading a checkpoint that includes its state.

```bash
export NUM_LAYERS=9
export HIDDEN_SIZE=256
export FFN_HIDDEN_SIZE=1368
export MOE_FFN_HIDDEN_SIZE=176
export MOE_LAYER_FREQ="[0]*1+[1]*8"
export MOE_LMC_LOSS_COEFF=0.01
source configs/model/flame-moe.sh
export CHECKPOINT_DIR="$(pwd)/weights/example-run"
export ITER=2121
printf '%s\n' "$ITER" > "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

(
  cd lm-evaluation-harness
  CKPT="$ITER" PYTHONPATH="$PWD/../Megatron-LM" CUDA_VISIBLE_DEVICES=0 \
  torchrun --nproc_per_node=1 --master_port=12345 -m lm_eval \
    "${MODEL_ARGS[@]}" --bf16 --seq-length 2048 --micro-batch-size 32 \
    --num_fewshot 0 --batch_size 16 --max-tokens-to-oom 10000000 \
    --seed 42 --load "$CHECKPOINT_DIR" --model megatron_lm \
    --tasks openbookqa,winogrande --output_path ../results/example-run/zero-shot

  CKPT="$ITER" PYTHONPATH="$PWD/../Megatron-LM" CUDA_VISIBLE_DEVICES=0 \
  torchrun --nproc_per_node=1 --master_port=12346 -m lm_eval \
    "${MODEL_ARGS[@]}" --bf16 --seq-length 2048 --micro-batch-size 32 \
    --num_fewshot 10 --batch_size 16 --max-tokens-to-oom 10000000 \
    --seed 42 --load "$CHECKPOINT_DIR" --model megatron_lm \
    --tasks piqa,arc_easy,arc_challenge,hellaswag \
    --output_path ../results/example-run/ten-shot
)
```

The existing `scripts/evaluate.sh` provides a cloud/SLURM alternative, but it needs adaptation: source the matching model configuration inside the job so that `MODEL_ARGS` is populated, point the download step to the actual checkpoint location, provide the private environment file, and adjust GPU allocation. It currently requests one GPU while starting two workers on device IDs 0 and 1. Results are written under `results/`; that script redirects task-group logs under `logs/evaluate/`.

## Attribution and licensing

The supplied `.gitmodules` records these dependency sources: [Megatron-LM fork](https://github.com/yuzc19/Megatron-LM), [NVIDIA Apex](https://github.com/NVIDIA/apex), [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine), and [evaluation-harness fork](https://github.com/yuzc19/lm-evaluation-harness). Their source trees and upstream attribution are retained. Nested `.git` pointer files were omitted because they point to repository metadata that is not part of this source snapshot.

Consult `Megatron-LM/LICENSE`, `apex/LICENSE`, `TransformerEngine/LICENSE`, `lm-evaluation-harness/LICENSE.md`, and the nested third-party license/notice files for their respective terms. The supplied FLAME-MoE root does not contain a separate license, and the added regularizer retains its supplied copyright notice. This README does not assign a new license to the original modifications or override upstream terms.
