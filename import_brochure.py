# import_brochure.py - Updated for multiple PDFs

from vector_store import VectorStore
from config import config
import os

def main():
    print("="*60)
    print("📚 JAMB BROCHURE IMPORT TOOL - Multiple PDFs")
    print("="*60)
    
    # Check if data folder exists
    if not os.path.exists(config.DATA_FOLDER):
        print(f"\n❌ Data folder not found: {config.DATA_FOLDER}")
        print(f"\nPlease create the folder and add your PDFs:")
        for pdf in config.PDF_FILES:
            print(f"  - {pdf}")
        return
    
    # Check which PDFs exist
    print("\n🔍 Checking PDF files...")
    found_pdfs = []
    missing_pdfs = []
    
    for pdf in config.PDF_FILES:
        pdf_path = os.path.join(config.DATA_FOLDER, pdf)
        if os.path.exists(pdf_path):
            found_pdfs.append(pdf)
            print(f"  ✅ {pdf}")
        else:
            missing_pdfs.append(pdf)
            print(f"  ❌ {pdf} (missing)")
    
    if not found_pdfs:
        print("\n❌ No PDFs found! Please add your PDFs to the 'data' folder.")
        return
    
    print(f"\n📊 Found {len(found_pdfs)} PDF files to process")
    if missing_pdfs:
        print(f"⚠️ {len(missing_pdfs)} PDFs are missing (optional)")
    
    # Create vector store
    vs = VectorStore()
    
    # Load all PDFs
    print("\n📄 Loading and chunking PDFs...")
    if not vs.load_all_pdfs():
        print("❌ Failed to load PDFs")
        return
    
    # Create index
    print("\n🔤 Creating embeddings (this takes time for many PDFs)...")
    if not vs.create_index():
        return
    
    # Save
    print("\n💾 Saving to disk...")
    vs.save()
    
    print("\n" + "="*60)
    print("✅ IMPORT COMPLETE!")
    print(f"📊 Total chunks: {len(vs.chunks)}")
    print(f"📚 Faculties loaded: {', '.join(vs.get_available_faculties()[:5])}...")
    print("\n🚀 You can now start the API with: python app.py")
    print("="*60)

if __name__ == "__main__":
    main()