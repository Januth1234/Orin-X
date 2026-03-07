"""
Phi-4-reasoning-vision-15B fine-tuning on TPU (v5e-8 or similar) with FSDP.
Uses bf16 (no 4-bit; BitsAndBytes does not support TPU). Same data as run_finetune.py.

Prerequisites: TPU VM with PyTorch/XLA (e.g. Google Cloud TPU v5e-8).
  export PJRT_DEVICE=TPU   # if not set by default

Usage:
  python run_finetune_tpu.py --data-path /path/to/unified_txt --output-dir /path/out
  DATA_PATH=... OUTPUT_DIR=... python run_finetune_tpu.py
"""

import os
import sys
import random
import argparse
from pathlib import Path

# Prefer TPU when available
os.environ.setdefault("PJRT_DEVICE", "TPU")

# --- Config (override with env or CLI) ---
DEFAULT_DATA_PATH = "/kaggle/working/data"
DEFAULT_OUTPUT_DIR = "/tmp/phi4-vision-tpu"
MODEL_ID = "microsoft/Phi-4-reasoning-vision-15B"

MAX_SAMPLES = 500_000   # TPU VM often has more RAM; increase if needed
MAX_LENGTH = 256
BATCH_SIZE = 4         # per TPU core; 8 cores -> effective batch 32
GRADIENT_ACCUM = 4
LR = 2e-5
EPOCHS = 1
LORA_R = 16


def _minimal_fsdp_args():
    """XLA/FSDP args for Trainer when optimum-tpu is not available. May not be supported in all transformers versions."""
    return {
        "xla": True,
        "xla_fsdp_v2": True,
        "xla_fsdp_grad_ckpt": True,
        "fsdp": "full_shard",
    }


# Keys that often cause TypeError on older transformers (Colab/Kaggle); do not pass these.
_XLA_FSDP_KEYS = {"xla", "xla_fsdp_v2", "xla_fsdp_grad_ckpt", "fsdp"}


def _filter_supported_training_args(extra: dict):
    """Drop xla/fsdp keys that cause TypeError on many Colab/Kaggle transformers builds."""
    return {k: v for k, v in extra.items() if k not in _XLA_FSDP_KEYS}


def load_corpus_capped(path: Path, max_samples: int):
    rows = []
    for f in sorted(path.glob("unified_*.txt")):
        if not f.is_file() or len(rows) >= max_samples:
            break
        with open(f, "r", encoding="utf-8") as fp:
            for line in fp:
                if len(rows) >= max_samples:
                    break
                line = line.strip()
                if len(line) < 20:
                    continue
                rows.append({"text": line})
    return rows


def main():
    p = argparse.ArgumentParser(description="Phi-4 vision fine-tune on TPU (FSDP + bf16 + LoRA)")
    p.add_argument("--data-path", default=os.environ.get("DATA_PATH", DEFAULT_DATA_PATH), help="Dir with unified_*.txt")
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR), help="Save adapter + tokenizer")
    p.add_argument("--max-samples", type=int, default=MAX_SAMPLES, help=f"Max lines (default {MAX_SAMPLES})")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--max-steps", type=int, default=-1, help="If > 0, run only this many steps (e.g. 1 to test)")
    p.add_argument("--skip-train", action="store_true", help="Only load data + model")
    args = p.parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phi-4-reasoning-vision-15B TPU (FSDP + bf16 + LoRA) ===\n")

    # 1) Install deps (skip optimum-tpu to avoid Kaggle dependency conflicts; use Trainer built-in XLA/FSDP)
    print("--- Installing dependencies ---")
    import subprocess
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers", "datasets", "accelerate", "peft", "trl", "sentencepiece", "protobuf",
    ], check=False)

    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, TrainingArguments
    try:
        from transformers import Trainer
    except ImportError:
        from transformers.trainer import Trainer
    from peft import LoraConfig, get_peft_model, TaskType
    from datasets import Dataset

    # 2) Optimum-TPU optional (Kaggle often has conflicting deps); fallback = Trainer native XLA/FSDP
    use_optimum_fsdp = False
    try:
        from optimum.tpu import fsdp_v2  # noqa: F401
        fsdp_v2.use_fsdp_v2()
        use_optimum_fsdp = True
    except (ImportError, ModuleNotFoundError, Exception):
        use_optimum_fsdp = False
        os.environ.setdefault("XLA_USE_SPMD", "1")
        os.environ.setdefault("XLA_USE_BF16", "1")
    if not use_optimum_fsdp:
        print("Using Trainer native XLA/FSDP (optimum-tpu not installed).")

    # 3) Data
    print("--- Loading corpus ---")
    all_rows = load_corpus_capped(data_path, args.max_samples)
    if not all_rows:
        raise SystemExit(f"No rows from {data_path}. Check DATA_PATH.")
    random.seed(42)
    random.shuffle(all_rows)
    split = int(0.95 * len(all_rows))
    train_rows = all_rows[:split]
    eval_rows = all_rows[split:]
    ds_train = Dataset.from_list(train_rows)
    ds_eval = Dataset.from_list(eval_rows) if eval_rows else None
    print(f"Train: {len(train_rows)}, Eval: {len(eval_rows) or 0}")

    # 4) Tokenizer
    print("--- Loading tokenizer ---")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(examples):
        out = tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors=None,
        )
        # Causal LM: labels = input_ids, -100 for padding
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        labels = [[id_ if id_ != pad_id else -100 for id_ in ids] for ids in out["input_ids"]]
        out["labels"] = labels
        return out

    ds_train = ds_train.map(tokenize, batched=True, remove_columns=["text"])
    if ds_eval is not None:
        ds_eval = ds_eval.map(tokenize, batched=True, remove_columns=["text"])
    ds_train.set_format("torch")
    if ds_eval is not None:
        ds_eval.set_format("torch")

    # 5) Model (bf16, no quantization on TPU)
    print("--- Loading model (bf16, FSDP will shard) ---")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.gradient_checkpointing_enable()

    # FSDP training args: use optimum-tpu if available, else Trainer native XLA/FSDP
    if use_optimum_fsdp:
        try:
            fsdp_training_args = fsdp_v2.get_fsdp_training_args(model)
        except Exception as e:
            print(f"Warning: get_fsdp_training_args failed ({e}). Using minimal XLA/FSDP args.")
            fsdp_training_args = _minimal_fsdp_args()
    else:
        fsdp_training_args = _minimal_fsdp_args()

    # LoRA
    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)

    # Move model to TPU so training actually runs (Trainer may not do this when xla args are stripped)
    try:
        import torch_xla.core.xla_model as xm
        model = model.to(xm.xla_device())
        print("Model moved to TPU device.")
    except Exception as e:
        print(f"Note: Could not move to XLA device ({e}). Continuing anyway.")

    if args.skip_train:
        print("--- Skip train requested. Done.")
        return

    # 6) Train (only pass FSDP/XLA args that this transformers version accepts)
    print("--- Training (TPU FSDP) ---")
    extra_args = _filter_supported_training_args(fsdp_training_args)
    if not extra_args and fsdp_training_args:
        print("Note: This transformers version does not accept xla/fsdp args; relying on XLA env vars.")
    train_kw = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM,
        learning_rate=LR,
        num_train_epochs=args.epochs,
        bf16=True,
        logging_steps=50,
        save_strategy="epoch",
        eval_strategy="epoch" if ds_eval is not None else "no",
        dataloader_drop_last=True,
        **extra_args,
    )
    if args.max_steps > 0:
        train_kw["max_steps"] = args.max_steps
    training_args = TrainingArguments(**train_kw)
    # Some envs (Colab) use a Trainer that doesn't accept tokenizer
    import inspect
    sig = inspect.signature(Trainer.__init__)
    trainer_kw = dict(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_eval,
    )
    if "tokenizer" in sig.parameters:
        trainer_kw["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kw)
    print("Starting trainer.train() (first step may take 5-15 min on TPU)...")
    import sys
    sys.stdout.flush()
    try:
        trainer.train()
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"\n=== Done. Saved to {output_dir} ===")


if __name__ == "__main__":
    main()
