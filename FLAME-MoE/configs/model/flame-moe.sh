#!/bin/bash
# Model configuration with FLAME MoE.

MODEL_ARGS=(
    # Network Size
    --hidden-size $HIDDEN_SIZE
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --num-layers $NUM_LAYERS
    --num-attention-heads 16
    --swiglu
    --max-position-embeddings 2048
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --untie-embeddings-and-output-weights
    --position-embedding-type rope
    --disable-bias-linear

    # Mixture of Experts
    --moe-ffn-hidden-size $MOE_FFN_HIDDEN_SIZE
    --num-experts 64
    --moe-router-topk 6
    --moe-shared-expert-intermediate-size $((2 * MOE_FFN_HIDDEN_SIZE))
    --moe-layer-freq $MOE_LAYER_FREQ
    --moe-router-dtype fp32
    --moe-router-pre-softmax
    --moe-router-score-function softmax
    --moe-aux-loss-coeff 0.01
    --moe-z-loss-coeff 0.001
    --moe-lmc-loss-coeff "${MOE_LMC_LOSS_COEFF:-0.0}"
    --moe-lmc-rank "${MOE_LMC_RANK:-16}"
    --moe-lmc-beta "${MOE_LMC_BETA:-0.9}"
    --moe-lmc-reduction "${MOE_LMC_REDUCTION:-mean}"
    --moe-lmc-centering "${MOE_LMC_CENTERING:-none}"
    --moe-lmc-max-samples-per-expert "${MOE_LMC_MAX_SAMPLES_PER_EXPERT:-128}"
    --moe-lmc-basis-update-interval "${MOE_LMC_BASIS_UPDATE_INTERVAL:-16}"

    # Regularization
    --hidden-dropout 0.0
    --attention-dropout 0.0

    # Initialization
    --init-method-std 0.02

    # Tokenizer
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model EleutherAI/pythia-12b
)
