import os
import pathlib

def create_distillation_structure():
    """Create the context distillation and citation project structure with empty files"""
    
    # Define the complete folder structure
    structure = {
        "": [  # Root directory files
            "config.yaml",
            "requirements.txt",
            "app.py",
            ".env",
            "readme.md",
            "test-nb.ipynb"
        ],
        "data/raw/health_docs": [
            "policy_terms.txt",
            "policy_updates.txt",
            "agent_notes.txt",
            "hospital_faq.txt"
        ],
        "data/embeddings": [
            "faiss_openai/",
            "faiss_gemini/"
        ],
        "data/db": [
            "policy.db"
        ],
        "utils": [
            "loader.py",
            "retriever_faiss.py",
            "retriever_bm25.py",
            "retriever_sqlite.py",
            "distiller.py",
            "citation_engine.py",
            "hallucination_guard.py",
            "helpers.py"
        ]
    }
    
    print("Creating Context Distillation & Citation Project structure...")
    
    # Create all folders and files
    for folder, items in structure.items():
        # Create folder if it doesn't exist
        if folder:
            os.makedirs(folder, exist_ok=True)
            print(f"📁 Created folder: {folder}/")
        
        # Create files within the folder
        for item in items:
            file_path = os.path.join(folder, item) if folder else item
            
            # Handle directories (ending with /)
            if item.endswith('/'):
                os.makedirs(file_path, exist_ok=True)
                print(f"📁 Created folder: {file_path}")
            else:
                # Create empty file
                pathlib.Path(file_path).touch()
                print(f"📄 Created file: {file_path}")
    
    print("\n✅ Context Distillation & Citation Project structure created successfully!")
    print("📂 All files and folders are now ready.")

if __name__ == "__main__":
    create_distillation_structure()