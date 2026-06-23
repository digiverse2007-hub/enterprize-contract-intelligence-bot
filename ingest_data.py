import os
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

# DB Configuration Path
DB_PATH = Path(__file__).parent / "audit_system.db"

# Load Key
env_path = Path(__file__).parent / "gemini_key.env"
load_dotenv(dotenv_path=env_path)
api_key = os.getenv("GEMINI_API_KEY")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=api_key)

# 1. Wipe out the old database records
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
print("Clearing out old database records...")
db.delete_collection()

# 2. Re-initialize a clean collection
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# 3. Create mock data for separate files
contract_a_chunks = [
    Document(page_content="This Agreement can be terminated by either party giving 30 days written notice. Early termination results in no liability.", metadata={"source": "contract_a.pdf"}),
    Document(page_content="The total aggregate liability of the Vendor under this Agreement is capped at 1x the annual contract value.", metadata={"source": "contract_a.pdf"})
]

contract_b_chunks = [
    Document(page_content="Termination requires 90 days prior written notice. If terminated early, Customer shall pay a cancellation penalty of $5,000.", metadata={"source": "contract_b.pdf"}),
    Document(page_content="Vendor maintains unlimited liability regarding any data breaches, security incidents, or confidentiality violations.", metadata={"source": "contract_b.pdf"})
]

# 4. Save to database with separate source tags
print("Uploading Contract A chunks...")
db.add_documents(contract_a_chunks)

print("Uploading Contract B chunks...")
db.add_documents(contract_b_chunks)

print("\nDatabase reset complete! Your vector metadata is now isolated.")

# 5. NEW: LOG FILE SPEC METADATA TO SQLITE
def log_document_to_sqlite(file_name: str, documents: list[Document]):
    """Calculates approximate file size from string content and records to SQLite."""
    # Compute total character length across chunks as a simulated byte size
    simulated_size_bytes = sum(len(doc.page_content) for doc in documents)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT OR REPLACE INTO document_metadata (file_name, file_size_bytes)
            VALUES (?, ?)
        """, (file_name, simulated_size_bytes))
        conn.commit()
        print(f"Logged SQL metadata for: {file_name} ({simulated_size_bytes} bytes)")
    except sqlite3.Error as e:
        print(f"Database error logging metadata for {file_name}: {e}")
    finally:
        conn.close()

print("\nLogging document specifications to Relational DB...")
log_document_to_sqlite("contract_a.pdf", contract_a_chunks)
log_document_to_sqlite("contract_b.pdf", contract_b_chunks)
print("SQL metadata logging complete!")
