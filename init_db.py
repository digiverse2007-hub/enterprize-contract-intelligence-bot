import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "audit_system.db"

def initialize_database():
    """Creates the SQLite database and initializes the required tables."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. Create document_metadata table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS document_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT UNIQUE NOT NULL,
            upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            file_size_bytes INTEGER NOT NULL
        )
    """)
    
    # 2. Create audit_logs table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_query TEXT NOT NULL,
            doc_a_name TEXT NOT NULL,
            doc_b_name TEXT NOT NULL,
            detected_risks TEXT NOT NULL, -- Will store a summary or comma-separated list of risk levels
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    conn.close()
    print(f"Database successfully initialized at: {DB_PATH}")

if __name__ == "__main__":
    initialize_database()
