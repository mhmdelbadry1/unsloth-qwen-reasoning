#!/bin/bash
# Quick verification script - runs basic checks before training

echo "════════════════════════════════════════════════════════════════"
echo "🔍 PRE-TRAINING VERIFICATION"
echo "════════════════════════════════════════════════════════════════"

# Check Python version
echo -e "\n📌 Python Version:"
python --version

# Check GPU availability
echo -e "\n🎮 GPU Check:"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}'); print(f'Current GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# Check if required packages are installed
echo -e "\n📦 Checking Required Packages:"
python -c "
try:
    import torch
    print('✅ torch:', torch.__version__)
except ImportError:
    print('❌ torch: NOT INSTALLED')

try:
    import transformers
    print('✅ transformers:', transformers.__version__)
except ImportError:
    print('❌ transformers: NOT INSTALLED')

try:
    import datasets
    print('✅ datasets:', datasets.__version__)
except ImportError:
    print('❌ datasets: NOT INSTALLED')

try:
    import unsloth
    print('✅ unsloth: INSTALLED')
except ImportError:
    print('❌ unsloth: NOT INSTALLED - Run: pip install unsloth')

try:
    import trl
    print('✅ trl:', trl.__version__)
except ImportError:
    print('❌ trl: NOT INSTALLED')
"

# Test dataset loading
echo -e "\n📚 Testing Dataset Connection:"
python -c "
from datasets import load_dataset
print('Loading 5 samples...')
ds = load_dataset('Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B', split='train[:5]')
print(f'✅ Successfully loaded {len(ds)} samples')
print(f'✅ Columns: {ds.column_names}')
" 2>&1 | head -20

# Check disk space
echo -e "\n💾 Disk Space (current directory):"
df -h . | tail -1

echo -e "\n════════════════════════════════════════════════════════════════"
echo "🎯 VERIFICATION COMPLETE"
echo "════════════════════════════════════════════════════════════════"
echo -e "\nIf all checks pass, you're ready to train!"
echo "Run: python train_reasoning_model.py"
