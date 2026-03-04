# import_practice_questions.py - Import WAEC/JAMB past question PDFs

from practice_vector_store import PracticeVectorStore
import os


def main():
    print("=" * 60)
    print("📚 PRACTICE QUESTIONS IMPORT TOOL")
    print("=" * 60)

    folder = PracticeVectorStore.PRACTICE_PDF_FOLDER

    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"\n📁 Created folder: {folder}")
        print("\nPlease add your WAEC/JAMB past question PDFs using this naming convention:")
        print("  waec_mathematics.pdf")
        print("  waec_english_language.pdf")
        print("  jamb_physics.pdf")
        print("  jamb_chemistry.pdf")
        print("  jamb_biology.pdf")
        print("  jamb_economics.pdf")
        print("\nThen run this script again.")
        return

    pvs = PracticeVectorStore()

    print("\n📄 Loading practice PDFs...")
    if not pvs.load_all_pdfs():
        print("❌ No PDFs loaded. Add PDFs to the folder and try again.")
        return

    print("\n🔤 Creating embeddings...")
    if not pvs.create_index():
        print("❌ Failed to create index.")
        return

    print("\n💾 Saving...")
    pvs.save()

    print("\n" + "=" * 60)
    print("✅ PRACTICE IMPORT COMPLETE!")
    print(f"📊 Chunks: {len(pvs.chunks)}")
    print(f"📚 Subjects: {', '.join(pvs.get_available_subjects())}")
    print(f"📝 Exam types: {', '.join(pvs.get_available_exam_types())}")
    print("\n🚀 Restart app.py to activate practice mode.")
    print("=" * 60)


if __name__ == "__main__":
    main()