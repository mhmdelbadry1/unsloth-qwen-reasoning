#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test RAG Pipeline
Verifies that the RAG system can ingest and search documents correctly
"""

import sys
import os
sys.path.insert(0, 'src')

from rag_pipeline import AdvancedRAG

print("="*70)
print("🧪 TESTING RAG PIPELINE")
print("="*70)

# Initialize RAG
print("\n📦 Initializing RAG...")
rag = AdvancedRAG(persist_directory="./chroma_db_test")

# Ingest documents
print("\n📄 Ingesting project_info.md...")
rag.ingest_documents(["project_info.md"])
print("✅ Document ingested")

# Test queries
test_queries = [
    "What is GRPO?",
    "How many GPUs are used?",
    "What is the model accuracy?",
    "Tell me about the training configuration",
    "What reward functions are used?"
]

print("\n" + "="*70)
print("🔍 RUNNING TEST QUERIES")
print("="*70)

for query in test_queries:
    print(f"\n❓ Query: {query}")
    results = rag.search(query, k=2)
    
    if results:
        print(f"✅ Found {len(results)} results:")
        for i, result in enumerate(results, 1):
            print(f"\n  Result {i} (Score: {result['score']:.3f}):")
            print(f"  {result['text'][:200]}...")
    else:
        print("❌ No results found")

print("\n" + "="*70)
print("✅ RAG PIPELINE TEST COMPLETE")
print("="*70)
