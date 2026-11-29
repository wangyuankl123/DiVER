# DiVER

Experimental code accompanying the manuscript **DiVER: An Expert-Centric Framework for Representation Diversification in Mixture-of-Experts**.

This collection integrates expert-output coherence regularization into three existing training pipelines.

## Pipelines

| Directory | Experiment workflow | Documentation |
| --- | --- | --- |
| [`FLAME-MoE/`](FLAME-MoE/) | Sparse MoE pretraining with a Megatron-based stack; evaluation and representation analysis | [Setup, training, and evaluation](FLAME-MoE/README.md) |
| [`MiniMind/`](MiniMind/) | Small language-model pretraining and supervised fine-tuning | [Setup, training, and generation](MiniMind/README.md) |
| [`MixLoRA/`](MixLoRA/) | Parameter-efficient fine-tuning with mixtures of LoRA experts | [Setup, fine-tuning, and evaluation](MixLoRA/README.md) |

```text
DiVER/
├── README.md
├── FLAME-MoE/
│   └── README.md
├── MiniMind/
│   └── README.md
└── MixLoRA/
    └── README.md
```

The root README is the entry point for the collection. Each pipeline README documents the code in its own directory, including its environment, inputs, commands, configuration, and implementation locations.

## Getting started

1. Choose a pipeline from the table above.
2. Create a separate Python environment for that pipeline and follow its installation instructions. The three projects have different dependency and CUDA requirements.
3. Obtain the required datasets, tokenizers, and backbone models. Follow the preparation steps and directory conventions in the corresponding README.
4. Run commands from the working directory specified in that README. Configure input and output paths for your environment before launching a job.

Each pipeline has its own installation steps and training launcher. Training corpora, benchmark datasets, and pretrained or trained model weights are obtained separately; small test fixtures and tokenizer assets are retained where supplied.

## Implementation guide

The added regularization operates on expert representations collected during training. Its integration includes expert-output summarization, principal-direction estimation, and a coherence loss added to the existing training objective. The implementations retain identifiers such as `mutual_coherence`, `mc_loss`, and `mc_*` for their functions and settings.

Use each pipeline README to locate its regularizer and loss integration, and to identify the supported model and routing configurations. The checked-in code and configuration files define the behavior of this release; hyperparameters, update schedules, and entry points are documented separately for each pipeline.
