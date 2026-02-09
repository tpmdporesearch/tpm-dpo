"""
Entry-point script for TPM-DPO training.

Notes:
- Hugging Face / W&B login are kept optional; supply tokens via environment variables
  (e.g. from `.env`) rather than interactive prompts.
"""

from __future__ import annotations

import gc
import os

# Load .env file if exists (for HF_TOKEN, WANDB_API_KEY)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, use environment variables

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import set_seed

from config import (
    BETA,
    BF16,
    BETA_MAPPING,
    DATASET_NAME,
    DO_EVAL,
    EPSILON,
    EVAL_SPLIT,
    EVAL_STEPS,
    EVAL_STRATEGY,
    GRADIENT_ACCUMULATION_STEPS,
    GRADIENT_CHECKPOINTING,
    LEARNING_RATE,
    LOGGING_STEPS,
    LR_SCHEDULER_TYPE,
    MAX_LENGTH,
    MAX_PROMPT_LENGTH,
    MAX_STEPS,
    MODEL_NAME,
    NUM_GPUS,
    NUM_TRAIN_EPOCHS,
    OUTPUT_DIR,
    PER_DEVICE_EVAL_BATCH_SIZE,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    REPORT_TO,
    RESUME_FROM_CHECKPOINT,
    RUN_NAME,
    SAVE_STEPS,
    SAVE_STRATEGY,
    SCHEDULER_HIDDEN_DIM,
    SCHEDULER_LAMBDA,
    SCHEDULER_LR,
    SCHEDULER_NUM_LAYERS,
    SEED,
    TRAIN_SPLIT,
    WARMUP_RATIO,
    TPMDPOConfig,
    print_config,
)
from trainer import TPMDPOTrainer


def maybe_login_hf() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        return
    try:
        from huggingface_hub import login

        login(token=token)
    except Exception:
        # Keep behavior non-fatal
        pass


def maybe_login_wandb() -> None:
    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        return
    try:
        import wandb

        wandb.login(key=api_key)
    except Exception:
        pass


def main() -> None:
    set_seed(SEED)

    maybe_login_hf()
    maybe_login_wandb()

    print_config()

    # Check GPU
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total GPU Memory: {gpu_memory:.1f} GB")
    else:
        raise RuntimeError("No GPU available!")

    # Load model
    # For multi-GPU with accelerate: don't use device_map="auto"
    # Accelerate will handle device placement
    print(f"Loading model: {MODEL_NAME}")
    print(f"  Multi-GPU mode: {NUM_GPUS} GPUs")

    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        # FlashAttention is optional - uncomment if installed:
        # "attn_implementation": "flash_attention_2",
    }

    # Only use device_map="auto" for single GPU
    # For multi-GPU, let accelerate/trainer handle device placement
    if NUM_GPUS == 1:
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)
    ref_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    print("Model loaded (standard attention)!")
    print(f"   Parameters: {model.num_parameters() / 1e9:.2f}B")

    # Load dataset
    print(f"Loading dataset: {DATASET_NAME}")
    columns = ["chosen", "rejected"]
    dataset = load_dataset(DATASET_NAME)
    train_dataset = dataset[TRAIN_SPLIT].select_columns(columns)
    if EVAL_SPLIT:
        eval_dataset = dataset[EVAL_SPLIT].select_columns(columns)
    else:
        eval_dataset = None

    print("Dataset loaded!")
    print(f"   Train samples: {len(train_dataset)}")
    if eval_dataset:
        print(f"   Eval samples: {len(eval_dataset)}")

    # Clean up memory
    gc.collect()
    torch.cuda.empty_cache()

    training_args = TPMDPOConfig(
        run_name=RUN_NAME,
        output_dir=OUTPUT_DIR,
        bf16=BF16,
        beta=BETA,
        epsilon=EPSILON,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        warmup_ratio=WARMUP_RATIO,
        max_length=MAX_LENGTH,
        max_prompt_length=MAX_PROMPT_LENGTH,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        max_steps=MAX_STEPS,
        logging_steps=LOGGING_STEPS,
        report_to=REPORT_TO,
        save_strategy=SAVE_STRATEGY,
        save_steps=SAVE_STEPS,
        seed=SEED,
        do_eval=DO_EVAL,
        eval_strategy=EVAL_STRATEGY,
        eval_steps=EVAL_STEPS,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    )
    print("[OK] Training arguments configured (AdamW)")
    print("  Training config:")
    print(f"    optim = {training_args.optim}")
    print(f"    learning_rate = {training_args.learning_rate}")
    print(f"    beta = {training_args.beta}, epsilon = {training_args.epsilon}")
    print(f"    per_device_train_batch_size = {training_args.per_device_train_batch_size}")
    print(f"    gradient_accumulation_steps = {training_args.gradient_accumulation_steps}")
    print(f"    effective_batch = {PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * NUM_GPUS}")
    print(f"    num_train_epochs = {training_args.num_train_epochs}, max_length = {training_args.max_length}")

    torch.cuda.empty_cache()

    trainer = TPMDPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        # Scheduler parameters
        scheduler_hidden_dim=SCHEDULER_HIDDEN_DIM,
        scheduler_num_layers=SCHEDULER_NUM_LAYERS,
        scheduler_lambda=SCHEDULER_LAMBDA,
        scheduler_lr=SCHEDULER_LR,
        beta_mapping=BETA_MAPPING,
    )

    print("Trainer initialized")
    print(
        f"   Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e9:.2f}B"
    )

    print("=" * 70)
    print("TRAINING: TPM-DPO (Token-level Prefix Monotonicity for DPO)")
    print("=" * 70)
    print(f"Output: {OUTPUT_DIR}")

    # Resume only if output_dir has valid checkpoint(s); otherwise train from scratch
    resume = False
    if RESUME_FROM_CHECKPOINT and os.path.isdir(OUTPUT_DIR):
        resume = any(
            d.startswith("checkpoint-") and os.path.isdir(os.path.join(OUTPUT_DIR, d))
            for d in os.listdir(OUTPUT_DIR)
        )
    if resume:
        print("Resuming from latest checkpoint in output directory")
        trainer.train(resume_from_checkpoint=True)
    else:
        if RESUME_FROM_CHECKPOINT and os.path.isdir(OUTPUT_DIR):
            print("No checkpoint found in output directory; training from scratch")
        trainer.train()

    trainer.save_model(OUTPUT_DIR)
    print(f"\nTraining complete! Model saved to {OUTPUT_DIR}")

    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print()
    print(f"Model saved to: {OUTPUT_DIR}")
    print()

    if trainer.state.log_history:
        final_metrics = trainer.state.log_history[-1]
        print("Final metrics:")
        print("-" * 50)
        for key, value in final_metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")

    print()
    print("To load the model:")
    print("  from transformers import AutoModelForCausalLM")
    print(f"  model = AutoModelForCausalLM.from_pretrained('{OUTPUT_DIR}')")

    # Test the trained model
    model.eval()
    test_prompt = "What is machine learning?"

    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": test_prompt}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        input_text = test_prompt

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("Test Prompt:", test_prompt)
    print("\nModel Response:")
    print(response)


if __name__ == "__main__":
    main()
