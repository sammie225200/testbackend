# practice_vector_store.py - Vector store dedicated to WAEC/JAMB past questions

import os
import pickle
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from config import config


class PracticeVectorStore:
    """
    Separate vector store for WAEC/JAMB past question PDFs.
    Kept separate from the admission brochure vector store.
    """

    STORE_PATH = "data/practice_vector_store"

    # PDFs containing past WAEC/JAMB questions
    # Add your actual past question PDF filenames here
    PRACTICE_PDF_FOLDER = "data/practice_questions"

    def __init__(self):
        print("📚 Initializing practice vector store...")
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.index = None
        self.chunks: List[str] = []
        self.metadata: List[Dict] = []

    def load_all_pdfs(self) -> bool:
        """Load all past question PDFs from the practice folder."""
        folder = self.PRACTICE_PDF_FOLDER

        if not os.path.exists(folder):
            print(f"⚠️ Practice questions folder not found: {folder}")
            print("   Create the folder and add your WAEC/JAMB past question PDFs.")
            return False

        pdf_files = [f for f in os.listdir(folder) if f.endswith(".pdf")]

        if not pdf_files:
            print(f"⚠️ No PDFs found in {folder}")
            return False

        print(f"📄 Found {len(pdf_files)} practice PDF(s)")
        all_chunks = []

        for pdf_file in pdf_files:
            pdf_path = os.path.join(folder, pdf_file)
            print(f"  📖 Loading: {pdf_file}")

            try:
                loader = PyPDFLoader(pdf_path)
                documents = loader.load()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=600,
                    chunk_overlap=100
                )
                chunks = splitter.split_documents(documents)

                # Detect exam type and subject from filename
                # Convention: "waec_mathematics.pdf", "jamb_physics.pdf"
                name_parts = pdf_file.replace(".pdf", "").split("_", 1)
                exam_type = name_parts[0].lower() if len(name_parts) > 1 else "general"
                subject = name_parts[1].replace("_", " ").title() if len(name_parts) > 1 else pdf_file

                for chunk in chunks:
                    all_chunks.append({
                        "content": chunk.page_content,
                        "metadata": {
                            "source": pdf_file,
                            "exam_type": exam_type,
                            "subject": subject,
                            "page": chunk.metadata.get("page", 0)
                        }
                    })

                print(f"    ✅ {len(chunks)} chunks — {exam_type.upper()} {subject}")

            except Exception as e:
                print(f"    ❌ Error loading {pdf_file}: {e}")

        self.chunks = [c["content"] for c in all_chunks]
        self.metadata = [c["metadata"] for c in all_chunks]

        print(f"\n✅ Total practice chunks: {len(self.chunks)}")
        return len(self.chunks) > 0

    def create_index(self) -> bool:
        """Embed all chunks and build the FAISS index."""
        if not self.chunks:
            print("❌ No chunks to embed.")
            return False

        print("🔤 Embedding practice questions...")
        embeddings = self.model.encode(self.chunks, show_progress_bar=True)
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype(np.float32))

        print(f"✅ Practice index built: {self.index.ntotal} vectors")
        return True

    def search(self, query: str, k: int = 10, exam_type: str = None, subject: str = None) -> List[Dict]:
        """Search for relevant past question chunks."""
        if self.index is None or not self.chunks:
            return []

        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype(np.float32), k * 3)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= len(self.chunks):
                continue

            meta = self.metadata[idx]

            # Optional filtering by exam type or subject
            if exam_type and meta.get("exam_type", "").lower() != exam_type.lower():
                continue
            if subject and subject.lower() not in meta.get("subject", "").lower():
                continue

            similarity = max(0, 1 - (distances[0][i] / 100))
            results.append({
                "content": self.chunks[idx],
                "metadata": meta,
                "similarity": round(similarity, 2)
            })

            if len(results) >= k:
                break

        return results

    def save(self):
        os.makedirs(self.STORE_PATH, exist_ok=True)

        with open(os.path.join(self.STORE_PATH, "chunks.pkl"), "wb") as f:
            pickle.dump({"chunks": self.chunks, "metadata": self.metadata}, f)

        if self.index:
            faiss.write_index(
                self.index,
                os.path.join(self.STORE_PATH, "index.faiss")
            )

        print(f"💾 Practice vector store saved to {self.STORE_PATH}")

    def load(self) -> bool:
        try:
            with open(os.path.join(self.STORE_PATH, "chunks.pkl"), "rb") as f:
                data = pickle.load(f)
                self.chunks = data["chunks"]
                self.metadata = data["metadata"]

            index_path = os.path.join(self.STORE_PATH, "index.faiss")
            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)

            print(f"✅ Practice vector store loaded: {len(self.chunks)} chunks")
            return True
        except Exception as e:
            print(f"⚠️ Could not load practice vector store: {e}")
            return False

    def get_available_subjects(self) -> List[str]:
        if not self.metadata:
            return []
        return list(set(m.get("subject", "") for m in self.metadata if m.get("subject")))

    def get_available_exam_types(self) -> List[str]:
        if not self.metadata:
            return []
        return list(set(m.get("exam_type", "") for m in self.metadata if m.get("exam_type")))