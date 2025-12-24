#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model Loader for Streamlit App
Pre-loads all models at startup to avoid loading delays
"""

import torch
from unsloth import FastLanguageModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

class ModelManager:
    """Manages multiple models with GPU distribution"""
    
    def __init__(self):
        self.models = {}
        self.tokenizers = {}
        
    def load_sft_model(self):
        """Load SFT model on GPU 0-2"""
        print("📦 Loading SFT Model...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="qwen_multi_gpu/final",
            max_seq_length=3072,
            dtype=None,
            load_in_4bit=True,
            device_map={"": [0, 1, 2]}  # Use GPUs 0-2
        )
        FastLanguageModel.for_inference(model)
        self.models['sft'] = model
        self.tokenizers['sft'] = tokenizer
        print("✅ SFT Model loaded on GPUs 0-2")
        
    def load_grpo_model(self):
        """Load GRPO model on GPU 3-5"""
        print("📦 Loading GRPO Model...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="reasoning_model_grpo/checkpoint-40",
            max_seq_length=3072,
            dtype=None,
            load_in_4bit=True,
            device_map={"": [3, 4, 5]}  # Use GPUs 3-5
        )
        FastLanguageModel.for_inference(model)
        self.models['grpo'] = model
        self.tokenizers['grpo'] = tokenizer
        print("✅ GRPO Model loaded on GPUs 3-5")
        
    def load_hf_quantized_model(self):
        """Load HF quantized model on GPU 6-7"""
        print("📦 Loading HF Quantized Model...")
        model = AutoModelForCausalLM.from_pretrained(
            "mhmdelbadry1/qwen-reasoning-grpo-4bit",
            device_map={"": [6, 7]},  # Use GPUs 6-7
            trust_remote_code=True,
            load_in_4bit=True
        )
        tokenizer = AutoTokenizer.from_pretrained("mhmdelbadry1/qwen-reasoning-grpo-4bit")
        self.models['hf_quantized'] = model
        self.tokenizers['hf_quantized'] = tokenizer
        print("✅ HF Quantized Model loaded on GPUs 6-7")
        
    def load_all(self):
        """Load all models"""
        print("\n" + "="*70)
        print("🚀 LOADING ALL MODELS")
        print("="*70)
        self.load_sft_model()
        self.load_grpo_model()
        self.load_hf_quantized_model()
        print("\n" + "="*70)
        print("✅ ALL MODELS READY")
        print("="*70 + "\n")
        
    def generate_stream(self, model_key, prompt, max_new_tokens=512):
        """
        Generate response with streaming (yields tokens as they're generated)
        """
        model = self.models[model_key]
        tokenizer = self.tokenizers[model_key]
        
        # Format prompt
        messages = [{
            "role": "user",
            "content": prompt + "\nPlease reason step-by-step. You must use <reasoning> tags (not <think>) for your thought process and <answer> tags for the final result."
        }]
        
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        
        # Stream generation
        from transformers import TextIteratorStreamer
        from threading import Thread
        
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
        
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()
        
        # Yield tokens as they come
        for new_text in streamer:
            yield new_text
            
        thread.join()

# Global model manager (singleton)
_model_manager = None

def get_model_manager():
    """Get or create the global model manager"""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
        _model_manager.load_all()
    return _model_manager
