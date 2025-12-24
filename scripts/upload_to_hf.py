#!/usr/bin/env python3
"""
Upload the prepared model to Hugging Face Hub
"""

from huggingface_hub import HfApi, create_repo
import os

# Configuration
MODEL_PATH = "hf_upload/qwen-reasoning-grpo-4bit"
REPO_NAME = "qwen-reasoning-grpo-4bit"  # Change this to your preferred name
USERNAME = None  # Will be auto-detected from login

print("=" * 70)
print("📤 UPLOADING TO HUGGING FACE HUB")
print("=" * 70)

# Initialize API
api = HfApi()

# Get username
try:
    user_info = api.whoami()
    USERNAME = user_info['name']
    print(f"\n✅ Logged in as: {USERNAME}")
except Exception as e:
    print(f"\n❌ Not logged in! Please run: huggingface-cli login")
    print(f"Error: {e}")
    exit(1)

# Create repository
repo_id = f"{USERNAME}/{REPO_NAME}"
print(f"\n📦 Creating repository: {repo_id}")

try:
    create_repo(
        repo_id=repo_id,
        repo_type="model",
        exist_ok=True,
        private=False  # Set to True if you want a private repo
    )
    print("✅ Repository created/verified")
except Exception as e:
    print(f"⚠️  Repository might already exist: {e}")

# Upload model
print(f"\n⬆️  Uploading model files...")
try:
    api.upload_folder(
        folder_path=MODEL_PATH,
        repo_id=repo_id,
        repo_type="model",
    )
    print("✅ Upload complete!")
    print(f"\n🎉 Model available at: https://huggingface.co/{repo_id}")
except Exception as e:
    print(f"❌ Upload failed: {e}")
    exit(1)
