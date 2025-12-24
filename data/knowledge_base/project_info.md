# Deep Reasoning Model
This project implements a Chain-of-Thought (CoT) reasoning model using Unsloth and GRPO.

## Deep Reasoning AI - Project Documentation

## Overview
This project implements a Chain-of-Thought reasoning model using GRPO (Generative Reward Policy Optimization) for enhanced mathematical and logical reasoning.

## Models

### 1. SFT (Supervised Fine-Tuning)
- **Location:** `qwen_multi_gpu/final`
- **Base Model:** Qwen/Qwen2.5-1.5B-Instruct
- **Training:** Supervised learning on GSM8K dataset
- **GPU Assignment:** 0-2

### 2. GRPO (Reinforcement Learning)
- **Location:** `reasoning_model_grpo/checkpoint-40`
- **Training Method:** GRPO with 3 reward functions
- **Training Steps:** 40
- **Math Accuracy:** 98.5%
- **GPU Assignment:** 3-5

### 3. HF Quantized
- **Location:** Hugging Face Hub (mhmdelbadry1/qwen-reasoning-grpo-4bit)
- **Quantization:** 4-bit NF4
- **Size:** 3.09GB
- **GPU Assignment:** 6-7

## Training Details

### GRPO Reward Functions
1. **XML Format Reward (1.0):** Correct use of `<reasoning>` and `<answer>` tags
2. **Correctness Reward (2.0):** Answer matches ground truth from GSM8K
3. **Soft Format Reward (0.2):** Partial credit for attempting structure

### Training Configuration
- Learning Rate: 4e-6
- Max Completion Length: 512 tokens
- Batch Size: 4
- Number of Generations: 4 (per prompt)

## Performance Benchmarks

### Task Results
1. **Quadratic Equations:** 100% accuracy
2. **Probability (Dice):** 100% accuracy (5/36 correct)
3. **Logic Puzzles:** Strong performance
4. **Scientific Explanations:** Detailed, accurate responses
5. **Code Generation:** Complete, working solutions
6. **Creative Tasks:** Structured XML output

## Usage

### Running the Demo
```bash
./deploy_demo.sh
```

### Model Selection
- **GRPO:** Best for math and logic
- **SFT:** Baseline performance
- **HF Quantized:** Deployment-ready, smaller size

### RAG Integration
Enable RAG in the sidebar to query this documentation alongside model reasoning.

## File Structure
```
reasoning_model/
├── src/
│   ├── train_grpo.py       # GRPO training script
│   ├── test_reasoning_model.py  # Inference script
│   ├── model_manager.py    # Multi-model loader
│   └── rag_pipeline.py     # RAG implementation
├── app.py                  # Streamlit frontend
├── deploy_demo.sh          # Launch script
└── plot/                   # Visualization scripts
```

## Technical Notes

### GPU Distribution
- Total GPUs: 8 (NVIDIA RTX A6000)
- SFT: GPUs 0-2
- GRPO: GPUs 3-5
- HF Quantized: GPUs 6-7

### Streaming Inference
The app uses `TextIteratorStreamer` for ChatGPT-style token-by-token display.

### Known Behaviors
- **Sheep Problem:** GRPO applies mathematical logic (17-9=8) instead of linguistic interpretation
- **Truncation:** Responses limited to 512 tokens during training, handled gracefully in inference

## Citation
```bibtex
@misc{qwen-reasoning-grpo-2024,
  title={Qwen 2.5 GRPO Reasoning Model},
  author={Mohamed Elbadry},
  year={2024},
  howpublished={\url{https://huggingface.co/mhmdelbadry1/qwen-reasoning-grpo-4bit}}
}
```
