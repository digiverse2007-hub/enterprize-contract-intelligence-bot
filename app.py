import os
import sqlite3
import uuid
import io
from pathlib import Path
from typing import List, Literal
from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. ENVIRONMENT & STYLING CONFIGURATION
# ==========================================
st.set_page_config(page_title="Legal Contract Audit Pipeline", layout="wide")
st.title("⚖️ Contract Audit Dashboard")
st.caption("AI-Powered Side-by-Side Legal Variance & Risk Assessment")

DB_PATH = Path(__file__).parent / "audit_system.db"
ENV_PATH = Path(__file__).parent / "gemini_key.env"
load_dotenv(dotenv_path=ENV_PATH)
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Missing Gemini API Key! Ensure 'gemini_key.env' is present with GEMINI_API_KEY.")
    st.stop()

# Initialize unique multi-user session tokens 
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "audit_results" not in st.session_state:
    st.session_state.audit_results = None
# ==========================================
# 1b. AUTOMATIC DATABASE INITIALIZATION
# ==========================================
def init_db():
    """Ensures the SQLite database and required schemas exist on startup."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        # Create document metadata table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_metadata (
                file_name TEXT PRIMARY KEY,
                file_size_bytes INTEGER,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Create audit logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                user_query TEXT,
                doc_a_name TEXT,
                doc_b_name TEXT,
                detected_risks TEXT,
                executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
    except sqlite3.Error as e:
        st.error(f"Database Initialization Error: {e}")
    finally:
        conn.close()

# Run the initialization setup immediately
init_db()
# ==========================================
# 2. CORE ENGINES INITIALIZATION
# ==========================================
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=api_key)
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0.0)

# ==========================================
# 3. STRICT PYDANTIC VALIDATION SCHEMA
# ==========================================
class AuditItem(BaseModel):
    topic: str = Field(description="The specific clause topic being compared (e.g., 'Termination Notice Period')")
    contract_a_findings: str = Field(description="Direct facts from Contract A. If missing, write 'ERROR: Insufficient context'")
    contract_b_findings: str = Field(description="Direct facts from Contract B. If missing, write 'ERROR: Insufficient context'")
    risk_level: Literal["Low", "Medium", "High"] = Field(description="The assessed risk level of the variance between contracts")
    financial_impact: str = Field(description="Estimated financial liability or penalty mentioned, or 'None'")
    recommended_action: str = Field(description="Strategic recommendation for the legal risk adjustment")

class ContractAuditReport(BaseModel):
    audit_records: List[AuditItem] = Field(description="A collection of side-by-side contract analysis records")

auditor_system_prompt = (
    "You are an elite corporate legal counsel and risk compliance auditor.\n"
    "Analyze the provided contract contexts and extract data into the requested structured schema.\n\n"
    "CRITICAL DIRECTIVES:\n"
    "1. Rely ONLY on the clear facts directly mentioned in the context. Do not assume.\n"
    "2. If a document does not contain information on an item, explicitly write 'ERROR: Insufficient context' for that contract's findings.\n"
    "Context:\n{context}"
)
prompt_template = ChatPromptTemplate.from_messages([("system", auditor_system_prompt), ("human", "{input}")])

# ==========================================
# 4. DATA PROCESSING & INGESTION FUNCTIONS
# ==========================================
def process_uploaded_file_to_chunks(uploaded_file, session_id):
    """Reads raw uploaded file streams and transforms them into isolated chunks."""
    # Since we are converting mock files to file uploaders, we convert file text lines into virtual chunks
    string_data = io.StringIO(uploaded_file.getvalue().decode("utf-8")).read()
    
    # Simple chunking approach based on lines/paragraphs for text files
    paragraphs = [p.strip() for p in string_data.split("\n\n") if p.strip()]
    
    chunks = []
    for paragraph in paragraphs:
        chunks.append(Document(
            page_content=paragraph,
            metadata={
                "source": uploaded_file.name,
                "session_id": session_id  # Multi-user sandbox barrier
            }
        ))
    return chunks

def log_document_to_sqlite(file_name: str, file_size: int):
    """Records uploaded document parameters cleanly into SQLite."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT OR REPLACE INTO document_metadata (file_name, file_size_bytes)
            VALUES (?, ?)
        """, (file_name, file_size))
        conn.commit()
    except sqlite3.Error as e:
        st.error(f"SQL Metadata Error: {e}")
    finally:
        conn.close()

def log_audit_session(query: str, doc_a: str, doc_b: str, records: List[AuditItem]):
    """Records audit query telemetry and analytical risk summaries into SQLite."""
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    for record in records:
        if record.risk_level in risk_counts:
            risk_counts[record.risk_level] += 1
            
    risk_summary_string = f"High: {risk_counts['High']}, Med: {risk_counts['Medium']}, Low: {risk_counts['Low']}"
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO audit_logs (session_id, user_query, doc_a_name, doc_b_name, detected_risks)
            VALUES (?, ?, ?, ?, ?)
        """, (st.session_state.session_id, query, doc_a, doc_b, risk_summary_string))
        conn.commit()
    except sqlite3.Error as e:
        st.error(f"SQL Log Error: {e}")
    finally:
        conn.close()

def format_docs(docs):
    formatted_chunks = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown Document")
        formatted_chunks.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n".join(formatted_chunks)

# ==========================================
# 5. UI STEP 1: SIDEBAR DASHBOARD (UPLOADS)
# ==========================================
with st.sidebar:
    st.header("📋 Document Repository")
    st.info(f"Current Session Token:\n`{st.session_state.session_id}`")
    
    file_a = st.file_uploader("Upload Contract A (.txt or .pdf plain text)", type=["txt", "pdf"])
    file_b = st.file_uploader("Upload Contract B (.txt or .pdf plain text)", type=["txt", "pdf"])
    
    if st.button("🚀 Process & Ingest Documents", use_container_width=True):
        if file_a and file_b:
            with st.spinner("Ingesting files and isolating vectors..."):
                # Parse and clean streams
                chunks_a = process_uploaded_file_to_chunks(file_a, st.session_state.session_id)
                chunks_b = process_uploaded_file_to_chunks(file_b, st.session_state.session_id)
                
                # Push safely to Chroma DB
                db.add_documents(chunks_a)
                db.add_documents(chunks_b)
                
                # Write to database audit trails
                log_document_to_sqlite(file_a.name, file_a.size)
                log_document_to_sqlite(file_b.name, file_b.size)
                
                st.success("Ingestion successful! Context isolated securely.")
        else:
            st.warning("Please upload both required documents before starting ingestion.")

# ==========================================
# 6. UI STEP 2 & 3: MAIN CHAT INTERFACE & EVALUATION
# ==========================================
st.subheader("🔍 Analysis Query Engine")
user_query = st.text_input(
    "What core conditions do you want to audit across both contracts?",
    placeholder="e.g., What are the termination notice periods and total aggregate liabilities?"
)

if st.button("⚖️ Run Comparative Audit Assessment", type="primary"):
    if not file_a or not file_b:
        st.error("Missing context! Ensure both files are uploaded and active in the sidebar framework.")
    elif not user_query:
        st.warning("Please enter a targeted query to focus the auditor's analytical attention.")
    else:
        with st.spinner("Executing compliance vector searches and structured analysis..."):
            # Multi-User Secure Filtering Matrix
            filter_a = {"$and": [{"session_id": st.session_state.session_id}, {"source": file_a.name}]}
            filter_b = {"$and": [{"session_id": st.session_state.session_id}, {"source": file_b.name}]}
            
            docs_a = db.similarity_search(user_query, k=4, filter=filter_a)
            docs_b = db.similarity_search(user_query, k=4, filter=filter_b)
            
            context_string = format_docs(docs_a + docs_b)
            formatted_prompt = prompt_template.format(context=context_string, input=user_query)
            
            # Execute Gemini Strict Structured Pipeline
            structured_llm = llm.with_structured_output(ContractAuditReport)
            report_output = structured_llm.invoke(formatted_prompt)
            
            # Save records directly to session memory
            records_list = [record.model_dump() for record in report_output.audit_records]
            st.session_state.audit_results = pd.DataFrame(records_list)
            
            # Relational tracking save
            log_audit_session(user_query, file_a.name, file_b.name, report_output.audit_records)

# Render results and engine outputs dynamically if they exist
if st.session_state.audit_results is not None:
    df = st.session_state.audit_results
    st.success("Analysis complete!")
    
    st.subheader("📊 Extracted Variance Matrix")
    st.dataframe(df, use_container_width=True)
    
    # Setup native download pipelines inside bytes engines
    csv_data = df.to_csv(index=False).encode('utf-8')
    
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
    excel_data = buffer.getvalue()
    
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="📥 Download Native CSV Report",
            data=csv_data,
            file_name="contract_audit_report.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col2:
        st.download_button(
            label="📥 Download Native Excel Spreadsheet (.xlsx)",
            data=excel_data,
            file_name="contract_audit_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
