#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset Inspection Script
Explore the Magpie-Reasoning dataset structure and examples
"""

from datasets import load_dataset
import re
from collections import Counter

DATASET_NAME = "Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B"
SAMPLE_SIZE = 100  # Load sample for inspection

print("=" * 80)
print("📊 MAGPIE-REASONING DATASET INSPECTION")
print("=" * 80)

# ============================================================================
# LOAD DATASET SAMPLE
# ============================================================================

print(f"📚 Loading {SAMPLE_SIZE} samples from: {DATASET_NAME}")
ds = load_dataset(DATASET_NAME, split=f"train[:{SAMPLE_SIZE}]")
print(f"✅ Loaded {len(ds)} samples\n")

# ============================================================================
# DATASET STRUCTURE
# ============================================================================

print("=" * 80)
print("📋 DATASET STRUCTURE")
print("=" * 80)

print("\n🔑 Available columns:")
for i, col in enumerate(ds.column_names, 1):
    print(f"  {i}. {col}")

print("\n📄 First example:")
print("-" * 80)
for key, value in ds[0].items():
    print(f"\n{key}:")
    print(f"  {str(value)[:200]}..." if len(str(value)) > 200 else f"  {value}")

# ============================================================================
# ANALYZE <THINK> TAGS
# ============================================================================

print("\n" + "=" * 80)
print("🤔 ANALYZING <think> TAGS")
print("=" * 80)

think_pattern = re.compile(r'<think>(.*?)</think>', re.DOTALL)

samples_with_think = 0
samples_without_think = 0
think_lengths = []

for example in ds:
    response = example["response"]
    matches = think_pattern.findall(response)
    
    if matches:
        samples_with_think += 1
        for match in matches:
            think_lengths.append(len(match.split()))
    else:
        samples_without_think += 1

print(f"\n📊 Statistics:")
print(f"  • Samples with <think> tags: {samples_with_think} ({samples_with_think/len(ds)*100:.1f}%)")
print(f"  • Samples without <think> tags: {samples_without_think} ({samples_without_think/len(ds)*100:.1f}%)")

if think_lengths:
    print(f"\n📏 Reasoning length (in words):")
    print(f"  • Average: {sum(think_lengths)/len(think_lengths):.1f} words")
    print(f"  • Min: {min(think_lengths)} words")
    print(f"  • Max: {max(think_lengths)} words")

# ============================================================================
# EXAMPLE CONVERSION
# ============================================================================

print("\n" + "=" * 80)
print("🔄 EXAMPLE FORMAT CONVERSION")
print("=" * 80)

def format_example(example):
    """Convert <think> tags to <reasoning><answer> format."""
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
            f"<start_of_turn>user\n{instruction}<end_of_turn>\n"
            f"<start_of_turn>model\n{formatted_response}<end_of_turn>"
        )
    }

# Find an example WITH <think> tags
example_with_think = None
for ex in ds:
    if "<think>" in ex["response"]:
        example_with_think = ex
        break

if example_with_think:
    print("\n📌 ORIGINAL FORMAT:")
    print("-" * 80)
    print(f"Instruction: {example_with_think['instruction']}")
    print(f"\nResponse: {example_with_think['response'][:400]}..." if len(example_with_think['response']) > 400 else f"\nResponse: {example_with_think['response']}")
    
    print("\n📌 CONVERTED FORMAT:")
    print("-" * 80)
    formatted = format_example(example_with_think)
    print(formatted["text"][:600] + "..." if len(formatted["text"]) > 600 else formatted["text"])

# ============================================================================
# INSTRUCTION CATEGORIES
# ============================================================================

print("\n" + "=" * 80)
print("📚 INSTRUCTION ANALYSIS")
print("=" * 80)

# Extract first few words to categorize
instruction_starts = []
for ex in ds:
    first_words = ' '.join(ex["instruction"].split()[:3])
    instruction_starts.append(first_words)

common_starts = Counter(instruction_starts).most_common(10)

print("\n🔝 Top 10 instruction patterns:")
for i, (pattern, count) in enumerate(common_starts, 1):
    print(f"  {i}. '{pattern}...' - {count} times ({count/len(ds)*100:.1f}%)")

# ============================================================================
# SAMPLE EXAMPLES
# ============================================================================

print("\n" + "=" * 80)
print("📝 SAMPLE EXAMPLES")
print("=" * 80)

for i in range(min(3, len(ds))):
    print(f"\n{'='*80}")
    print(f"EXAMPLE {i+1}")
    print(f"{'='*80}")
    
    example = ds[i]
    print(f"\n❓ INSTRUCTION:")
    print(f"   {example['instruction']}")
    
    print(f"\n💭 RESPONSE:")
    response_preview = example['response'][:300] + "..." if len(example['response']) > 300 else example['response']
    print(f"   {response_preview}")
    
    # Show if it has reasoning
    has_think = "<think>" in example['response']
    print(f"\n🧠 Has reasoning: {'✅ Yes' if has_think else '❌ No'}")

print("\n" + "=" * 80)
print("✅ INSPECTION COMPLETE")
print("=" * 80)
print("\n💡 Key Insights:")
print(f"  • Dataset contains {samples_with_think} examples with explicit reasoning")
print(f"  • Average reasoning length: {sum(think_lengths)/len(think_lengths):.0f} words" if think_lengths else "  • No reasoning found")
print(f"  • Ready for fine-tuning with <reasoning><answer> format conversion")
print("=" * 80)
