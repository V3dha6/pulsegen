import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def verify_database():
    print("--- Database Verification Tool ---")
    
    # 1. Check if the directory exists
    db_path = "data/vector_db"
    if not os.path.exists(db_path):
        print(f"❌ Error: Database folder '{db_path}' not found. Run main.py first.")
        return

    # 2. Load the database (must match your agent_logic.py settings)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    try:
        vector_db = Chroma(
            collection_name="app_topics",
            persist_directory=db_path,
            embedding_function=embeddings
        )
        
        # 3. Get all data
        results = vector_db.get()
        num_items = len(results['ids'])
        
        print(f"✅ Connection Successful!")
        print(f"📊 Total Entries Found: {num_items}")
        
        if num_items > 0:
            print("\n--- Sample Topics in Memory ---")
            # Show unique topics stored
            unique_topics = list(set(results['documents']))
            for i, topic in enumerate(unique_topics[:10]):
                print(f"{i+1}. {topic}")
        else:
            print("⚠️ Database is empty. Ensure main.py is successfully adding reviews.")

    except Exception as e:
        print(f"❌ Failed to read database: {e}")

if __name__ == "__main__":
    verify_database()