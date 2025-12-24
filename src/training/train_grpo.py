# GRPO Training - Peak Reasoning Performance
# Uses Reinforcement Learning (GRPO) to teach the model "correctness" via Math

import os
import re
import torch
from datasets import load_dataset, Dataset
from unsloth import FastLanguageModel, PatchFastRL
from unsloth import is_bfloat16_supported
from trl import GRPOConfig, GRPOTrainer

# ============================================================================
# CONFIGURATION
# ============================================================================

# Use the SFT model we just trained as the base
MODEL_NAME = "qwen_multi_gpu/final" 
OUTPUT_DIR = "reasoning_model_grpo"

# Hyperparameters
MAX_SEQ_LENGTH = 1024  # Increase for longer chains of thought
LORA_RANK = 32
GPU_ID = "5,3,6" 
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID

# ============================================================================
# REWARD FUNCTIONS
# ============================================================================

def extract_content(completion):
    """Helper to extract text from list/dict completion structures"""
    # If list, get last item (assistant response)
    if isinstance(completion, list):
        completion = completion[-1]
    # If dict, get content
    if isinstance(completion, dict):
        return completion.get("content", "")
    return str(completion)

def xml_match_reward_func(prompts, completions, **kwargs):
    """Reward for using the correct XML format <reasoning>...</reasoning><answer>...</answer>"""
    rewards = []
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    
    for completion in completions:
        content = extract_content(completion)
        
        # Check if regex matches the completion
        match = re.search(pattern, content, re.DOTALL)
        if match:
            rewards.append(1.0) 
        else:
            rewards.append(0.0)
    return rewards

def correctness_reward_func(prompts, completions, answer, **kwargs):
    """Reward for getting the correct answer (Compare with ground truth)"""
    rewards = []
    for completion, true_answer in zip(completions, answer):
        content = extract_content(completion)
        
        # Extract answer from tags
        response_answer = ""
        if "<answer>" in content and "</answer>" in content:
            start = content.find("<answer>") + 8
            end = content.find("</answer>")
            response_answer = content[start:end].strip()
        
        if true_answer in response_answer:
            rewards.append(2.0) 
        else:
            rewards.append(0.0)
    return rewards

def soft_format_reward_func(prompts, completions, **kwargs):
    """Small reward for at least having tags, even if malformed"""
    rewards = []
    for completion in completions:
        content = extract_content(completion)
        score = 0.0
        if "<reasoning>" in content: score += 0.1
        if "<answer>" in content: score += 0.1
        rewards.append(score)
    return rewards

# ============================================================================
# DATASET PREPARATION (GSM8K)
# ============================================================================

def prepare_dataset():
    # Load GSM8K (Code/Math dataset)
    ds = load_dataset("gsm8k", "main", split="train")
    
    # Format for GRPO
    # GRPO expects a list of prompts and a list of ground truths
    
    def process(example):
        return {
            "prompt": [
                {"role": "user", "content": example["question"] + "\nRespond with <reasoning>...</reasoning><answer>...</answer>"}
            ],
            "answer": example["answer"].split("####")[-1].strip() # Extract clean answer
        }
        
    return ds.map(process, remove_columns=ds.column_names)

# ============================================================================
# TRAINING SETUP
# ============================================================================

def main():
    # Patch for faster RL
    PatchFastRL("GRPO", FastLanguageModel)
    
    # Load Model (SFT Base)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        load_in_4bit = True,
        # fast_inference = True, # Disable valid auto-detection since it is broken
        gpu_memory_utilization = 0.8,
    )
    
    # Add LoRA adapters for RL - SKIP since model already has SFT adapters
    # model = FastLanguageModel.get_peft_model(
    #     model,
    #     r = LORA_RANK,
    #     target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
    #                      "gate_proj", "up_proj", "down_proj"],
    #     lora_alpha = LORA_RANK,
    #     use_gradient_checkpointing = "unsloth",
    #     random_state = 3407,
    # )
    
    # Manually enable gradients for existing LoRA adapters
    for name, param in model.named_parameters():
        if "lora" in name or "modules_to_save" in name:
            param.requires_grad = True
    
    # Prepare Data
    dataset = prepare_dataset()
    
    # GRPO Configuration
    training_args = GRPOConfig(
        output_dir = OUTPUT_DIR,
        run_name = "qwen_grpo_math_v2", # New run
        learning_rate = 4e-6, # Slightly lower for stability
        adam_beta1 = 0.9,
        adam_beta2 = 0.99,
        weight_decay = 0.1,
        warmup_ratio = 0.1,
        lr_scheduler_type = "cosine",
        logging_steps = 1,
        bf16 = is_bfloat16_supported(),
        fp16 = not is_bfloat16_supported(),
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 1, 
        num_generations = 4, 
        max_prompt_length = 256,
        max_completion_length = 512, # Revert to 512 for stability
        max_steps = 40, # Keep extended steps
        save_steps = 10,
        report_to = "none",
        use_vllm = False, # vLLM causing compilation errors, switching to standard generation
    )
    
    # Trainer
    trainer = GRPOTrainer(
        model = model,
        processing_class = tokenizer,
        reward_funcs = [
            xml_match_reward_func,
            correctness_reward_func,
            soft_format_reward_func,
        ],
        args = training_args,
        train_dataset = dataset,
    )
    
    print("🚀 Starting GRPO Training...")
    trainer.train()
    
    # Save
    model.save_pretrained("grpo_lora_final")
    print("✅ GRPO Training Complete!")

if __name__ == "__main__":
    main()
