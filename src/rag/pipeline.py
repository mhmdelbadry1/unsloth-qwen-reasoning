# Advanced RAG Pipeline
# Hybrid Search (BM25 + Vectors) + Reranking

import os
from typing import List, Dict, Any
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import fitz # PyMuPDF for PDFs

class AdvancedRAG:
    def __init__(self, persist_directory="./chroma_db"):
        """Initialize the RAG pipeline with Hybrid Search and Reranking."""
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.chroma_client.get_or_create_collection(
            name="reasoning_docs",
            embedding_function=embedding_functions.DefaultEmbeddingFunction()
        )
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        self.bm25 = None
        self.chunk_map = {} # Map ID to text for BM25
        
    def ingest_document(self, file_path: str):
        """Ingest a document (PDF or Text), chunk it, and index it."""
        print(f"📄 Ingesting: {file_path}")
        text = ""
        if file_path.endswith(".pdf"):
            doc = fitz.open(file_path)
            for page in doc:
                text += page.get_text()
        else:
            with open(file_path, 'r') as f:
                text = f.read()
                
        # Simple chunking (replace with RecursiveCharacterSplitter later)
        chunks = [text[i:i+500] for i in range(0, len(text), 450)]
        ids = [f"{os.path.basename(file_path)}_{i}" for i in range(len(chunks))]
        
        # Add to Vector DB
        self.collection.add(
            documents=chunks,
            ids=ids,
            metadatas=[{"source": file_path} for _ in chunks]
        )
        
        # Build BM25 Index (InMemory for now)
        # In prod, you'd load this from disk
        tokenized_corpus = [chunk.split(" ") for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.chunk_map = {i: chunk for i, chunk in enumerate(chunks)}
        
        print(f"✅ Ingested {len(chunks)} chunks.")
    
    def ingest_documents(self, file_paths: List[str]):
        """Ingest multiple documents"""
        for file_path in file_paths:
            self.ingest_document(file_path)
        
    def search(self, query: str, top_k: int = 20, k: int = 5) -> List[Dict[str, Any]]:
        """
        Hybrid Search:
        1. Get Top-K from Vector DB
        2. Get Top-K from BM25
        3. Merge and Deduplicate
        4. Rerank with Cross-Encoder
        5. Return Top-5
        """
        print(f"🔍 Searching for: {query}")
        
        # 1. Vector Search
        vector_results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        vector_docs = vector_results['documents'][0]
        
        # 2. BM25 Search (if initialized)
        bm25_docs = []
        if self.bm25:
            tokenized_query = query.split(" ")
            bm25_docs = self.bm25.get_top_n(tokenized_query, list(self.chunk_map.values()), n=top_k)
            
        # 3. Merge
        candidates = list(set(vector_docs + bm25_docs))
        
        if not candidates:
            return []
            
        # 4. Rerank
        pairs = [[query, doc] for doc in candidates]
        scores = self.reranker.predict(pairs)
        
        # Sort by score
        scored_results = sorted(list(zip(candidates, scores)), key=lambda x: x[1], reverse=True)
        
        # 5. Return Top Results with scores
        final_results = [{"text": doc, "score": float(score)} for doc, score in scored_results[:k]]
        return final_results

# Example Usage
if __name__ == "__main__":
    rag = AdvancedRAG()
    # rag.ingest_document("example.pdf")
    # results = rag.search("What is the conclusion?")
    # print(results)
