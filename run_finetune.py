"""
Run full Phi-4-reasoning-vision-15B QLoRA fine-tuning in one go.
Tuned for: 4 CPU cores, 2× T4 GPUs, 30 GB RAM (e.g. Kaggle).

Usage:
  python run_finetune.py
  # Or with env vars:
  DATA_PATH=/path/to/unified_txt  OUTPUT_DIR=/path/out  python run_finetune.py

Expects DATA_PATH to contain unified_*.txt (e.g. unified_si.txt, unified_ta.txt).
"""

import os
import sys
import random
import argparse
from pathlib import Path

# Reduce CUDA fragmentation (use new env name; keep old for compatibility)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --- Config (override with env or CLI) ---
DEFAULT_DATA_PATH = "/kaggle/input/datasets/januthnimnal/sinhala-and-tamil-random-sentences-for-data-train"
DEFAULT_OUTPUT_DIR = "/kaggle/working/phi4-vision-qlora"
MODEL_ID = "microsoft/Phi-4-reasoning-vision-15B"

MAX_SAMPLES = 250_000   # Cap lines to stay under 30 GB RAM
MAX_LENGTH = 256
BATCH_SIZE = 1
GRADIENT_ACCUM = 16
LR = 2e-5
EPOCHS = 1
LORA_R = 8
# Per-GPU cap so load is split across both GPUs + CPU (default 8; set MAX_GPU_GIB=10 if you have headroom).
_gpu_gib = int(os.environ.get("MAX_GPU_GIB", "8"))
MAX_MEMORY = {0: f"{_gpu_gib}GiB", 1: f"{_gpu_gib}GiB", "cpu": "26GiB"}
NUM_WORKERS = 2  # 4 cores; 2 for dataloader to leave headroom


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
    p = argparse.ArgumentParser(description="Phi-4 vision QLoRA fine-tune (2× T4, 30GB RAM)")
    p.add_argument("--data-path", default=os.environ.get("DATA_PATH", DEFAULT_DATA_PATH), help="Dir with unified_*.txt")
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR), help="Save adapter + tokenizer")
    p.add_argument("--max-samples", type=int, default=MAX_SAMPLES, help=f"Max lines to load (default {MAX_SAMPLES})")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--skip-train", action="store_true", help="Only load data + model, do not train")
    args = p.parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phi-4-reasoning-vision-15B QLoRA (2× T4, 30GB RAM) ===\n")

    # 1) Deps
    print("--- Installing dependencies ---")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "datasets", "accelerate", "peft", "bitsandbytes", "sentencepiece", "protobuf"], check=False)

    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig, TrainingArguments
    try:
        from transformers import Trainer
    except ImportError:
        from transformers.trainer import Trainer  # Kaggle/TPU envs sometimes don't re-export
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset

    # 2) Data
    print("--- Loading corpus ---")
    all_rows = load_corpus_capped(data_path, args.max_samples)
    if not all_rows:
        raise SystemExit(f"No rows from {data_path} (unified_*.txt). Check DATA_PATH.")
    random.seed(42)
    random.shuffle(all_rows)
    split = int(0.95 * len(all_rows))
    train_rows = all_rows[:split]
    eval_rows = all_rows[split:]
    ds_train = Dataset.from_list(train_rows)
    ds_eval = Dataset.from_list(eval_rows) if eval_rows else None
    print(f"Train: {len(train_rows)}, Eval: {len(eval_rows) or 0}")

    # 3) Tokenizer
    print("--- Loading tokenizer ---")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer = processor.tokenizer

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors=None,
        )

    ds_train = ds_train.map(tokenize, batched=True, remove_columns=["text"])
    if ds_eval is not None:
        ds_eval = ds_eval.map(tokenize, batched=True, remove_columns=["text"])
    ds_train.set_format("torch")
    if ds_eval is not None:
        ds_eval.set_format("torch")

    # 4) Model – force even split across 2 GPUs + CPU (avoid loading everything on GPU 1)
    print("--- Loading model (4-bit, even split 2 GPUs + CPU) ---")
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype="float16",
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    device_map = None
    try:
        # Pre-compute device_map so load respects max_memory (both GPUs + CPU, not just GPU 1)
        import torch as _torch
        from transformers import AutoConfig
        from accelerate import init_empty_weights, infer_auto_device_map
        config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        with init_empty_weights():
            model_empty = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        device_map = infer_auto_device_map(
            model_empty,
            max_memory=MAX_MEMORY,
            no_split_module_classes=getattr(model_empty, "_no_split_modules", []),
        )
        del model_empty
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
        print("Using pre-computed device_map (even split)")
    except Exception as e:
        print(f"Pre-compute device_map skipped ({e}); using device_map='auto'")
        device_map = "auto"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        device_map=device_map,
        max_memory=MAX_MEMORY if device_map == "auto" else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora)

    if args.skip_train:
        print("--- Skip train requested. Done.")
        return

    # 5) Train
    print("--- Training ---")
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM,
        learning_rate=LR,
        num_train_epochs=args.epochs,
        fp16=True,
        logging_steps=50,
        save_strategy="epoch",
        eval_strategy="epoch" if ds_eval is not None else "no",
        dataloader_num_workers=NUM_WORKERS,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_eval,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"\n=== Done. Adapter + tokenizer saved to {output_dir} ===")


if __name__ == "__main__":
    main()
