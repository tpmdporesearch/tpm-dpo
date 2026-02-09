"""
Configuration for TPM-DPO (Token-level Prefix Monotonicity for DPO).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

from trl import DPOConfig


@dataclass
class TPMDPOConfig(DPOConfig):
    epsilon: float = field(
        default=0.01,
        metadata={"help": "Parameter controlling the step size of KL penalty relaxation."},
    )
    def __post_init__(self):
        if self.reference_free == True:
            warnings.warn(
                "When using `TPMDPOTrainer`, you should set `reference_free=False`. "
                "We have set it for you, but you should do it yourself in the future."
            )
            self.reference_free = False

        if self.precompute_ref_log_probs == True:
            warnings.warn(
                "When using `TPMDPOTrainer`, you should set `precompute_ref_log_probs=True`. "
                "We have set it for you, but you should do it yourself in the future."
            )
            self.precompute_ref_log_probs = False

        if self.loss_type != "sigmoid":
            warnings.warn(
                "When using `TPMDPOTrainer`, you should set `loss_type=\"sigmoid\"`. "
                "We have set it for you, but you should do it yourself in the future."
            )
            self.loss_type = "sigmoid"

        super().__post_init__()


# ============================================
# TRAINING CONFIGURATION
# ============================================

# Model
MODEL_NAME = os.environ.get("MODEL_NAME", "RLHFlow/LLaMA3-SFT-v2")

# Dataset
DATASET_NAME = os.environ.get("DATASET_NAME", "HuggingFaceH4/ultrafeedback_binarized")
TRAIN_SPLIT = os.environ.get("TRAIN_SPLIT", "train_prefs")
EVAL_SPLIT = os.environ.get("EVAL_SPLIT", "test_prefs")

# Training args (matching paper's effective batch size = 8)
RUN_NAME = os.environ.get("RUN_NAME", "tpm_dpo")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "experiments/tpm_dpo")
BF16 = True
BETA = 0.01
EPSILON = 0.01

# === Multi-GPU: only change NUM_GPUS; gradient_accumulation is auto (effective_batch=8) ===
#   - 1 GPU:  NUM_GPUS=1 -> grad_accum=8
#   - 2 GPUs: NUM_GPUS=2 -> grad_accum=4
#   - 4 GPUs: NUM_GPUS=4 -> grad_accum=2
NUM_GPUS = 4  # <-- only this: set to number of GPUs you use
PER_DEVICE_TRAIN_BATCH_SIZE = 1  # Must be 1 for token-level (logits memory)
GRADIENT_ACCUMULATION_STEPS = 8 // NUM_GPUS  # Auto-adjust for multi-GPU (4 GPUs: 8//4=2)
PER_DEVICE_EVAL_BATCH_SIZE = 2

GRADIENT_CHECKPOINTING = True
LEARNING_RATE = 7e-7
LR_SCHEDULER_TYPE = "cosine"
WARMUP_RATIO = 0.1
MAX_LENGTH = 2048
MAX_PROMPT_LENGTH = 1800
NUM_TRAIN_EPOCHS = 1
MAX_STEPS = -1  # Full training (1 epoch)
LOGGING_STEPS = 1
REPORT_TO = "wandb"  # Set to "none" if not using wandb
SAVE_STRATEGY = "steps"
SAVE_STEPS = 0.2  # Save 5 times during training (matching paper)
SEED = 42
DO_EVAL = True
EVAL_STRATEGY = "steps"
EVAL_STEPS = 400  # Matching paper

# Resume from checkpoint (set to path or True to auto-detect latest)
RESUME_FROM_CHECKPOINT = True  # Auto-detect latest checkpoint. Set to None to train from scratch

# Scheduler parameters
SCHEDULER_HIDDEN_DIM = 512
SCHEDULER_NUM_LAYERS = 4
SCHEDULER_LAMBDA = 0.1  # lambda for exploration bonus
SCHEDULER_LR = 1e-4
BETA_MAPPING = "sigmoid"  # "sigmoid" (independent) or "softmax" (relative)


def print_config() -> None:
    print("=" * 60)
    print("Configuration (TPM-DPO)")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Dataset: {DATASET_NAME}")
    print(f"  beta = {BETA}, epsilon = {EPSILON}")
    print()
    print("Memory config (token-level needs logits -> batch=1):")
    print(f"  Number of GPUs: {NUM_GPUS}")
    print(f"  Batch size per GPU: {PER_DEVICE_TRAIN_BATCH_SIZE}")
    print(f"  Grad accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Effective batch: {NUM_GPUS * PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print("  + Gradient checkpointing")
    print("  + AdamW optimizer")
    print()
    print(
        f"Scheduler: hidden={SCHEDULER_HIDDEN_DIM}, layers={SCHEDULER_NUM_LAYERS}, lambda={SCHEDULER_LAMBDA}"
    )
