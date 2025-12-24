#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reasoning Model Inference Script
Test the fine-tuned reasoning model with custom prompts
"""

import os
import torch
import argparse
import time as import_time
from unsloth import FastModel
from transformers import TextStreamer

# ============================================================================
# CONFIGURATION
# ============================================================================
DEFAULT_MODEL_PATH = "/home/astro/reasoning_model/qwen_multi_gpu/final"
# Training Parameters (OPTIMIZED FOR SPEED)
MAX_SEQ_LENGTH = 1536  # Reduced from 3072 - 50% faster!
SAMPLE_SIZE = 3000  # Reduced from 10000 for quick iteration
VAL_SIZE = 0.1
LEARNING_RATE = 2e-4
BATCH_SIZE = 2  # Reduced from 4
GRADIENT_ACCUMULATION_STEPS = 8  # Increased to keep effective batch = 16
NUM_EPOCHS = 1
WARMUP_STEPS = 20  # Reduced
MAX_STEPS = 200  # Reduced for quick test (increase to 1000 later)
LOGGING_STEPS = 5
SAVE_STEPS = 100
OUTPUT_DIR = "./reasoning_model_output_fast"

# Standardized Prompts for SFT vs GRPO Comparison
COMPARISON_PROMPTS = [
    # 1. Math (Algebra)
    "Solve the equation: 3x^2 + 7x - 6 = 0. Show your steps.",
    
    # 2. Math (Probability)
    "If I roll two 6-sided dice, what is the probability that the sum is exactly 8?",
    
    # 3. Logic / Puzzle
    "A farmer has 17 sheep and all but 9 die. How many are left?",
    
    # 4. Science / Explanation
    "Explain why the sky is blue using the concept of Rayleigh scattering.",
    
    # 5. Coding (Python)
    "Write a Python function to check if a string is a palindrome, ignoring case and spaces. Explain the logic.",
    
    # 6. Creative / Planning
    "Plan a 3-day itinerary for a trip to Tokyo focusing on technology and food."
]

# GPU Settings - use single GPU for simplicity
GPU_ID = 5
os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_ID)

# ============================================================================
# LOAD MODEL
# ============================================================================

def load_model(model_path):
    """Load the fine-tuned reasoning model."""
    print("=" * 70)
    print("🧠 REASONING MODEL INFERENCE")
    print("=" * 70)
    print(f"\n📦 Loading model from: {model_path}")
    
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_path,
        dtype=None,
        max_seq_length=3072,
        load_in_4bit=True,
    )
    
    print("✅ Model loaded successfully!")
    return model, tokenizer

# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def generate_reasoning(model, tokenizer, prompt, max_new_tokens=1024, stream=True):
    """
    Generate reasoning and answer for a given prompt.
    
    Args:
        model: The loaded model
        tokenizer: The tokenizer
        prompt: User's question/instruction
        max_new_tokens: Maximum tokens to generate
        stream: Whether to stream output
    
    Returns:
        dict with 'reasoning', 'answer', and 'full_response'
    """
    # Format prompt with chat template
    messages = [{
        "role": "user",
        "content": prompt + "\nPlease reason step-by-step. You must use <reasoning> tags (not <think>) for your thought process and <answer> tags for the final result."
    }]
    
    input_text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
    )
    
    # Tokenize
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
    ).to("cuda")
    
    # Generate
    if stream:
        print("\n💭 Generating response...\n")
        print("-" * 70)
        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            streamer=streamer,
        )
        print("-" * 70)
    else:
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
        )
    
    # Decode response
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    # Extract reasoning and answer
    reasoning = ""
    answer = ""
    
    if "<reasoning>" in response and "</reasoning>" in response:
        reasoning_start = response.find("<reasoning>") + 11
        if "</reasoning>" in response:
            reasoning_end = response.find("</reasoning>")
            reasoning = response[reasoning_start:reasoning_end].strip()
        else:
            reasoning = response[reasoning_start:].strip() + " [TRUNCATED]"
    
    if "<answer>" in response and "</answer>" in response:
        answer_start = response.find("<answer>") + 8
        answer_end = response.find("</answer>")
        answer = response[answer_start:answer_end].strip()
    
    # Fallback if no structured format is found (e.g. creative tasks)
    if not reasoning and not answer:
        answer = response.strip()  # Treat whole response as answer
    
    return {
        "reasoning": reasoning,
        "answer": answer,
        "full_response": response
    }

# ============================================================================
# INTERACTIVE MODE
# ============================================================================

def interactive_mode(model, tokenizer):
    """Interactive prompt mode."""
    print("\n" + "=" * 70)
    print("🎯 INTERACTIVE MODE")
    print("=" * 70)
    print("Type your questions and get reasoning + answers.")
    print("Commands: 'quit' or 'exit' to stop")
    print("=" * 70 + "\n")
    
    while True:
        try:
            prompt = input("\n📝 Your question: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if not prompt:
                continue
            
            result = generate_reasoning(model, tokenizer, prompt, stream=True)
            
            # Display structured output
            print("\n" + "=" * 70)
            print("📊 STRUCTURED OUTPUT")
            print("=" * 70)
            
            if result["reasoning"]:
                print("\n🧠 REASONING:")
                print("-" * 70)
                print(result["reasoning"])
            
            if result["answer"]:
                print("\n✅ ANSWER:")
                print("-" * 70)
                print(result["answer"])
            
            print("\n" + "=" * 70)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")

# ============================================================================
# BATCH MODE (FILE INPUT)
# ============================================================================

def batch_mode(model, tokenizer, input_file, output_file):
    """Process prompts from a file."""
    print(f"\n📄 Processing prompts from: {input_file}")
    
    with open(input_file, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()]
    
    print(f"✓ Found {len(prompts)} prompts")
    
    results = []
    for i, prompt in enumerate(prompts, 1):
        print(f"\n[{i}/{len(prompts)}] Processing: {prompt[:50]}...")
        result = generate_reasoning(model, tokenizer, prompt, stream=False)
        results.append({
            "prompt": prompt,
            "reasoning": result["reasoning"],
            "answer": result["answer"],
            "full_response": result["full_response"]
        })
    
    # Save results
    import json
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to: {output_file}")

# ============================================================================
# TEST EXAMPLES
# ============================================================================

def test_examples(model, tokenizer, save_path=None):
    """Test with standardized comparison prompts."""
    print("\n" + "=" * 70)
    print("🧪 RUNNING STANDARDIZED BENCHMARK (Comparison Set)")
    print("=" * 70)
    
    results = []
    
    for i, prompt in enumerate(COMPARISON_PROMPTS, 1):
        print(f"\n{'='*70}")
        print(f"TEST {i}/{len(COMPARISON_PROMPTS)}")
        print(f"{'='*70}")
        print(f"❓ Question: {prompt}")
        
        start_time = import_time.time()
        result = generate_reasoning(model, tokenizer, prompt, stream=False)
        duration = import_time.time() - start_time
        
        print("\n🧠 REASONING:")
        print("-" * 70)
        print(result["reasoning"] if result["reasoning"] else "[No reasoning generated]")
        
        print("\n✅ ANSWER:")
        print("-" * 70)
        print(result["answer"] if result["answer"] else "[No answer generated]")
        
        results.append({
            "id": i,
            "prompt": prompt,
            "reasoning": result["reasoning"],
            "answer": result["answer"],
            "full_response": result["full_response"],
            "duration_seconds": duration
        })

    if save_path:
        import json
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Benchmark results saved to: {save_path}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Test reasoning model inference")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH,
                       help="Path to the fine-tuned model")
    parser.add_argument("--prompt", type=str, 
                       help="Single prompt to test")
    parser.add_argument("--batch", type=str,
                       help="File with prompts (one per line)")
    parser.add_argument("--output", type=str, default="predictions.json",
                       help="Output file for batch mode")
    parser.add_argument("--save_results", type=str,
                       help="JSON file to save benchmark results to")
    parser.add_argument("--test", action="store_true",
                       help="Run standardized comparison benchmark")
    parser.add_argument("--interactive", action="store_true",
                       help="Interactive prompt mode")
    parser.add_argument("--clean", action="store_true",
                       help="Output only the raw response (for frontend integration)")
    
    args = parser.parse_args()
    
    # Load model
    # Suppress loading messages if clean mode
    if not args.clean:
        model, tokenizer = load_model(args.model)
    else:
        # Silent load
        from unsloth import FastModel
        model, tokenizer = FastModel.from_pretrained(
            model_name=args.model,
            dtype=None,
            max_seq_length=3072,
            load_in_4bit=True,
        )

    # Determine mode
    if args.prompt:
        # Single prompt mode
        if not args.clean:
            print(f"\n❓ Prompt: {args.prompt}\n")
            
        result = generate_reasoning(model, tokenizer, args.prompt, stream=not args.clean)
        
        if not args.clean:
            print("\n" + "="*70)
            print("📊 RESULT")
            print("="*70)
            print(f"\n🧠 Reasoning:\n{result['reasoning']}")
            print(f"\n✅ Answer:\n{result['answer']}")
        else:
            # Clean output for frontend
            print(result['full_response'])
        
    elif args.batch:
        # Batch mode
        batch_mode(model, tokenizer, args.batch, args.output)
        
    elif args.test:
        # Test mode (Benchmark)
        test_examples(model, tokenizer, save_path=args.save_results)
        
    else:
        # Interactive mode (default)
        interactive_mode(model, tokenizer)

if __name__ == "__main__":
    main()
