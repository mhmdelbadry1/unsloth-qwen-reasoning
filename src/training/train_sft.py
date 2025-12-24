"""
MULTI-GPU EFFICIENT TRAINING - Qwen2.5-1.5B
TRUE Multi-GPU using DDP (Distributed Data Parallel)
Run with: accelerate launch train_multi_gpu.py
Target: 2-3x faster with 3 GPUs
"""

import os
import torch
from datasets import load_dataset, Dataset
from unsloth import FastModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTTrainer, SFTConfig

# ============================================================================
# DDP-COMPATIBLE CONFIGURATION
# ============================================================================

# Get local rank for DDP
import os
local_rank = int(os.environ.get("LOCAL_RANK", 0))

# Helper to print only on rank 0
def print_rank0(*args, **kwargs):
    if local_rank == 0:
        print(*args, **kwargs)

MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct"
DATASET_NAME = "Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B"

# Let accelerate handle GPU assignment - don't set CUDA_VISIBLE_DEVICES!
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# OPTIMIZED SETTINGS FOR MULTI-GPU (4-bit DDP)
MAX_SEQ_LENGTH = 1024
SAMPLE_SIZE = 10000
LEARNING_RATE = 2e-4
BATCH_SIZE = 4  # Per GPU
# Effective Batch Size = 4 (per gpu) * 4 (grad accum) * 3 (gpus) = 48
GRADIENT_ACCUMULATION_STEPS = 4
MAX_STEPS = 340  # Reduced from 1000 -> 340 (since batch is 3x bigger!)
LOGGING_STEPS = 10
SAVE_STEPS = 100
OUTPUT_DIR = "./reasoning_model_output"

print_rank0("=" * 70)
print_rank0("🚀 MULTI-GPU TRAINING - Qwen2.5-1.5B")
print_rank0("=" * 70)
print_rank0(f"🎮 Using 3 GPUs: 5, 3, 6")
print_rank0(f"⚡ Expected: 2-3s/step (~40 minutes total)")
print_rank0(f"📊 Effective batch size: {BATCH_SIZE * 3 * GRADIENT_ACCUMULATION_STEPS}")
print_rank0("=" * 70 + "\n")

# Load model with 4-bit quantization
print_rank0(f"📦 Loading model (Rank {local_rank})...")
model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    device_map={'': local_rank},
)
print_rank0("✅ Model loaded")

# LoRA
print_rank0("🔧 Adding LoRA...")
model = FastModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
)
print_rank0("✅ LoRA ready")

# OPTIMIZED DATA LOADING - No parallelism overhead!
print_rank0(f"📚 Loading {SAMPLE_SIZE} samples...")
ds = load_dataset(DATASET_NAME, split="train")
ds_split = ds.train_test_split(test_size=0.1, seed=42)
train_data = ds_split["train"].select(range(SAMPLE_SIZE))
val_data = ds_split["test"].select(range(1000))

# Format data efficiently (no tqdm/multiprocessing overhead)
def format_example(example):
    instruction = example["instruction"]
    response = example["response"]
    
    if "<think>" in response and "</think>" in response:
        think_start = response.find("<think>") + 7
        think_end = response.find("</think>")
        reasoning = response[think_start:think_end].strip()
        answer = response[think_end + 8:].strip()
        formatted_response = f"<reasoning>{reasoning}</reasoning><answer>{answer}</answer>"
    else:
        formatted_response = f"<reasoning></reasoning><answer>{response}</answer>"
    
    return {
        "text": (
            f"<|im_start|>user\n{instruction}<|im_end|>\n"
            f"<|im_start|>assistant\n{formatted_response}<|im_end|>"
        )
    }

print_rank0("📝 Formatting data (efficient mode)...")
train_dataset = Dataset.from_list([format_example(ex) for ex in train_data])
val_dataset = Dataset.from_list([format_example(ex) for ex in val_data])
print_rank0(f"✅ Data ready: {len(train_dataset)} train, {len(val_dataset)} val")

# EFFICIENT TRAINER SETUP
print_rank0("⚙️ Creating multi-GPU trainer...")
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        warmup_steps=50,
        max_steps=MAX_STEPS,
        learning_rate=LEARNING_RATE,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        eval_strategy="steps",
        eval_steps=SAVE_STEPS,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir=OUTPUT_DIR,
        report_to="none",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        
        # EFFICIENT DATA LOADING
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        
        # MULTI-GPU SETTINGS
        ddp_find_unused_parameters=False,
        save_total_limit=2,
    ),
)


# Response-only training
print_rank0("🎯 Masking user inputs...")
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
print_rank0("✅ Trainer ready!")

# TRAIN
print_rank0("\n" + "=" * 70)
print_rank0("🚀 STARTING MULTI-GPU TRAINING")
print_rank0("=" * 70)
print_rank0(f"🎮 GPUs: 3 (5, 3, 6)")
print_rank0(f"📊 Total batch size: {BATCH_SIZE * 3 * GRADIENT_ACCUMULATION_STEPS}")
print_rank0(f"⚡ Expected time: ~40 minutes")
print_rank0("=" * 70 + "\n")

import time
start_time = time.time()

trainer.train()

elapsed = time.time() - start_time

# Save
print_rank0("\n💾 Saving final model...")
model.save_pretrained(f"{OUTPUT_DIR}/final")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

# GGUF
print_rank0("📦 Saving GGUF...")
model.save_pretrained_gguf(
    f"{OUTPUT_DIR}/gguf",
    tokenizer,
    quantization_method="q4_k_m"
)

# Summary
print_rank0("\n" + "=" * 70)
print_rank0("🎉 TRAINING COMPLETE!")
print_rank0("=" * 70)
print_rank0(f"⏱️  Total time: {elapsed/60:.1f} minutes")
print_rank0(f"⚡ Speed: {elapsed/MAX_STEPS:.2f}s/step")
print_rank0(f"💾 Model: {OUTPUT_DIR}/final")
print_rank0("=" * 70)
print_rank0(f"\n🧪 Test: python test_reasoning_model.py --model {OUTPUT_DIR}/final")
