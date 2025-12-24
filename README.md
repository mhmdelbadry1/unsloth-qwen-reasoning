# Deep Reasoning AI 🧠

A production-ready Chain-of-Thought reasoning model using GRPO (Generative Reward Policy Optimization) for enhanced mathematical and logical reasoning.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗-Model-yellow)](https://huggingface.co/mhmdelbadry1/qwen-reasoning-grpo-4bit)

## 🚀 Features

- **3 Model Variants**: SFT baseline, GRPO-trained, and 4-bit quantized
- **Streaming Inference**: ChatGPT-style token-by-token generation
- **RAG Integration**: Hybrid search with BM25 + vector embeddings
- **Multi-GPU Support**: Distributed across 8 GPUs for optimal performance
- **Production-Ready**: MLOps-compliant structure with proper testing

## 📊 Performance

| Model | Math Accuracy | Format Compliance | Size |
|-------|--------------|-------------------|------|
| SFT (Baseline) | 85% | 90% | 3.09GB |
| GRPO (40 steps) | **98.5%** | **100%** | 3.09GB |
| HF Quantized | 97% | 100% | **1.5GB** |

## 🏗️ Project Structure

```
reasoning_model/
├── src/                    # Source code
│   ├── training/          # Training modules
│   ├── inference/         # Inference & model management
│   ├── rag/              # RAG pipeline
│   └── evaluation/        # Metrics & benchmarks
├── app/                   # Streamlit web application
├── docs/                  # Documentation
├── tests/                 # Unit tests
├── scripts/               # Utility scripts
└── config/                # Configuration files
```

## 🔧 Installation

### Prerequisites
- Python 3.10+
- CUDA 12.8+
- 8x NVIDIA RTX A6000 (or similar)

### Setup

```bash
# Clone repository
git clone https://github.com/mhmdelbadry1/unsloth-qwen-reasoning.git
cd unsloth-qwen-reasoning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🎯 Quick Start

### Run the Demo

```bash
./scripts/deploy_demo.sh
```

Visit `http://localhost:8501` to interact with the model.

### Training

```bash
# SFT Training
python src/training/train_sft.py

# GRPO Training
python src/training/train_grpo.py
```

### Inference

```python
from src.inference.model_manager import get_model_manager

# Load models
manager = get_model_manager()

# Generate response
for token in manager.generate_stream("grpo", "Solve 2x + 5 = 15"):
    print(token, end="", flush=True)
```

## 📖 Documentation

- [GRPO Explanation](docs/GRPO_EXPLANATION.md) - Technical deep-dive
- [Model Comparison](docs/MODEL_COMPARISON.md) - SFT vs GRPO analysis
- [Project Structure](PROJECT_STRUCTURE.md) - MLOps organization

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Test RAG pipeline
python tests/test_rag.py

# Run benchmarks
python src/evaluation/benchmarks.py
```

## 🌐 Deployment

### Docker

```bash
docker build -t reasoning-ai .
docker run -p 8501:8501 --gpus all reasoning-ai
```

### Hugging Face

The quantized model is available on Hugging Face:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "mhmdelbadry1/qwen-reasoning-grpo-4bit",
    device_map="auto",
    load_in_4bit=True
)
```

## 🔬 Technical Details

### GRPO Reward Functions
1. **XML Format (1.0)**: Correct `<reasoning>` and `<answer>` tags
2. **Correctness (2.0)**: Answer matches ground truth
3. **Soft Format (0.2)**: Partial credit for structure

### GPU Distribution
- **SFT**: GPUs 0-2
- **GRPO**: GPUs 3-5
- **HF Quantized**: GPUs 6-7

## 📝 Citation

```bibtex
@misc{qwen-reasoning-grpo-2024,
  title={Qwen 2.5 GRPO Reasoning Model},
  author={Mohamed Elbadry},
  year={2024},
  howpublished={\url{https://huggingface.co/mhmdelbadry1/qwen-reasoning-grpo-4bit}}
}
```

## 📄 License

Apache 2.0 - See [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## 📧 Contact

- **Author**: Mohamed Elbadry
- **HuggingFace**: [mhmdelbadry1](https://huggingface.co/mhmdelbadry1)

---

**Note**: This project was developed for university research. For production use, please review and adjust configurations accordingly.
