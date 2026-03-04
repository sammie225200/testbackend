# vector_store.py - Updated for multiple PDFs

import os
import pickle
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from config import config

class VectorStore:
    """Vector store for multiple JAMB brochure PDFs"""
    
    def __init__(self):
        print("📚 Initializing vector store...")
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.index = None
        self.chunks = []
        self.metadata = []
        
    def load_all_pdfs(self):
        """Load and chunk all PDFs in the data folder"""
        print(f"📄 Loading PDFs from {config.DATA_FOLDER}/...")
        
        pdf_paths = config.get_pdf_paths()
        found_files = 0
        all_chunks = []
        
        for pdf_path in pdf_paths:
            if not os.path.exists(pdf_path):
                print(f"  ⚠️ Not found: {os.path.basename(pdf_path)}")
                continue
            
            print(f"  📖 Loading: {os.path.basename(pdf_path)}")
            
            try:
                loader = PyPDFLoader(pdf_path)
                documents = loader.load()
                
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=config.CHUNK_SIZE,
                    chunk_overlap=config.CHUNK_OVERLAP
                )
                chunks = splitter.split_documents(documents)
                
                for chunk in chunks:
                    all_chunks.append({
                        "content": chunk.page_content,
                        "metadata": {
                            "source": os.path.basename(pdf_path),
                            "page": chunk.metadata.get("page", 0),
                            "faculty": os.path.basename(pdf_path).replace(".pdf", "")
                        }
                    })
                
                found_files += 1
                print(f"    ✅ {len(chunks)} chunks")
                
            except Exception as e:
                print(f"    ❌ Error: {e}")
        
        self.chunks = [chunk["content"] for chunk in all_chunks]
        self.metadata = [chunk["metadata"] for chunk in all_chunks]
        
        print(f"\n✅ Loaded {found_files} PDF files")
        print(f"📊 Total chunks: {len(self.chunks)}")
        
        return len(self.chunks) > 0
    
    def create_index(self):
        """Create FAISS index from chunks"""
        print("🔤 Creating embeddings (this may take a few minutes)...")
        
        if not self.chunks:
            print("❌ No chunks to embed")
            return False
        
        embeddings = self.model.encode(self.chunks, show_progress_bar=True)
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype(np.float32))
        
        print(f"✅ Created index with {self.index.ntotal} vectors")
        return True
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for relevant chunks across all PDFs"""
        if self.index is None:
            return []
        
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype(np.float32), k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.chunks):
                similarity = max(0, 1 - (distances[0][i] / 100))
                results.append({
                    "content": self.chunks[idx],
                    "metadata": self.metadata[idx],
                    "similarity": round(similarity, 2)
                })
        
        return results
    
    def search_by_faculty(self, query: str, faculty: str, k: int = 3) -> List[Dict]:
        """Search within a specific faculty PDF"""
        all_results = self.search(query, k=10)
        filtered = [r for r in all_results if r["metadata"].get("faculty") == faculty]
        return filtered[:k]
    
    def save(self):
        """Save to disk"""
        os.makedirs(config.VECTOR_STORE_PATH, exist_ok=True)
        
        with open(os.path.join(config.VECTOR_STORE_PATH, "chunks.pkl"), "wb") as f:
            pickle.dump({
                "chunks": self.chunks, 
                "metadata": self.metadata
            }, f)
        
        if self.index:
            faiss.write_index(self.index, os.path.join(config.VECTOR_STORE_PATH, "index.faiss"))
        
        print(f"💾 Saved to {config.VECTOR_STORE_PATH}")
    
    def load(self):
        """Load from disk"""
        try:
            with open(os.path.join(config.VECTOR_STORE_PATH, "chunks.pkl"), "rb") as f:
                data = pickle.load(f)
                self.chunks = data["chunks"]
                self.metadata = data["metadata"]
            
            index_path = os.path.join(config.VECTOR_STORE_PATH, "index.faiss")
            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)
            
            print(f"✅ Loaded {len(self.chunks)} chunks from {len(set(m['source'] for m in self.metadata))} PDFs")
            return True
        except Exception as e:
            print(f"⚠️ No existing vector store found: {e}")
            return False
    
    def get_available_faculties(self) -> List[str]:
        """Get list of unique faculties available in the vector store"""
        if not self.metadata:
            return []  # ✅ FIX: was missing — returned None, causing the crash
        return list(set(m.get("faculty", "") for m in self.metadata if m.get("faculty")))