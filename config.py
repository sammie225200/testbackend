# config.py - Updated for multiple PDFs

import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

class Config:
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
    
    # File paths
    DATA_FOLDER = "data"  # Folder containing all PDFs
    VECTOR_STORE_PATH = "data/vector_store"
    
    # List of all your PDFs
    PDF_FILES = [
        "agriculture.pdf",
        "administration.pdf", 
        "arts.pdf",
        "education.pdf",
        "engineering.pdf",
        "law.pdf",
        "list-of-courses.pdf",
        "list-of-schools.pdf",
        "medical.pdf",
        "nce-list-of-courses.pdf",
        "nce-list-of-schools.pdf",
        "poly-list-of-courses.pdf",
        "poly-list-of-schools.pdf",
        "sciences.pdf",
        "social-sciences.pdf"
    ]
    
    # Model settings
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 100
    
    @classmethod
    def get_pdf_paths(cls):
        """Get full paths to all PDFs"""
        return [os.path.join(cls.DATA_FOLDER, pdf) for pdf in cls.PDF_FILES]
    
    @classmethod
    def is_openai_ready(cls):
        return bool(cls.OPENAI_API_KEY) and cls.OPENAI_API_KEY.startswith("sk-")
    
    @classmethod
    def is_tavily_ready(cls):
        return bool(cls.TAVILY_API_KEY)

# Create a singleton instance
config = Config()