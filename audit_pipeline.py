import os
import sqlite3
from pathlib import Path
from typing import List, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# 1. SETUP & INITIALIZATION
env_path = Path(__file__).parent / "gemini_key.env"
db_path = Path(__file__).parent / "audit_system.db"
load_dotenv(dotenv_path=env_path)
api_key = os.getenv("GEMINI_API_KEY")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=api_key)
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0.0)


# 2. DEFINE THE PYDANTIC SCHEMA
class AuditItem(BaseModel):
    topic: str = Field(description="The specific clause topic being compared (e.g., 'Termination Notice Period')")
    contract_a_findings: str = Field(description="Direct facts from Contract A. If missing, write 'ERROR: Insufficient context'")
    contract_b_findings: str = Field(description="Direct facts from Contract B. If missing, write 'ERROR: Insufficient context'")
    risk_level: Literal["Low", "Medium", "High"] = Field(description="The assessed risk level of the variance between contracts")
    financial_impact: str = Field(description="Estimated financial liability or penalty mentioned, or 'None'")
    recommended_action: str = Field(description="Strategic recommendation for the legal risk adjustment")

class ContractAuditReport(BaseModel):
    audit_records: List[AuditItem] = Field(description="A collection of side-by-side contract analysis records")

# 3. PROMPT & STRATEGIC FILTERING
auditor_system_prompt = (
    "You are an elite corporate legal counsel and risk compliance auditor.\n"
    "Analyze the provided contract contexts and extract data into the requested structured schema.\n\n"
    "CRITICAL DIRECTIVES:\n"
    "1. Rely ONLY on the clear facts directly mentioned in the context. Do not assume.\n"
    "2. If a document does not contain information on an item, explicitly write 'ERROR: Insufficient context' for that contract's findings.\n"
    "Context:\n{context}"
)
prompt = ChatPromptTemplate.from_messages([("system", auditor_system_prompt), ("human", "{input}")])

def format_docs(docs):
    formatted_chunks = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown Document")
        formatted_chunks.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n".join(formatted_chunks)

# NEW DATABASE LOGGING HELPER
def log_audit_session(query: str, doc_a: str, doc_b: str, records: List[AuditItem]):
    """Saves the audit request metrics and extracted risks to the SQLite database."""
    # Summarize risk categories found during this session
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    for record in records:
        if record.risk_level in risk_counts:
            risk_counts[record.risk_level] += 1
            
    risk_summary_string = f"High: {risk_counts['High']}, Med: {risk_counts['Medium']}, Low: {risk_counts['Low']}"
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO audit_logs (user_query, doc_a_name, doc_b_name, detected_risks)
            VALUES (?, ?, ?, ?)
        """, (query, doc_a, doc_b, risk_summary_string))
        conn.commit()
        print("Audit session historical log successfully saved to DB.")
    except sqlite3.Error as e:
        print(f"Database error writing log: {e}")
    finally:
        conn.close()

# 4. RUN STRUCTURAL AUDIT PIPELINE
def run_structured_audit(query, doc_a_name, doc_b_name):
    docs_a = db.similarity_search(query, k=4, filter={"source": doc_a_name})
    docs_b = db.similarity_search(query, k=4, filter={"source": doc_b_name})
    context_string = format_docs(docs_a + docs_b)
    formatted_prompt = prompt.format(context=context_string, input=query)
    
    structured_llm = llm.with_structured_output(ContractAuditReport)
    return structured_llm.invoke(formatted_prompt)

# 5. EXECUTION AND EXPORT
if __name__ == "__main__":
    sample_query = "What are the termination notice periods and liabilities?"
    doc_a = "contract_a.pdf"
    doc_b = "contract_b.pdf"
    
    # Run pipeline
    structured_data = run_structured_audit(sample_query, doc_a, doc_b)
    
    # Process into Pandas Dataframe
    records_list = [record.model_dump() for record in structured_data.audit_records]
    df = pd.DataFrame(records_list)
    
    # Standard Exports
    df.to_csv("contract_audit_report.csv", index=False)
    df.to_excel("contract_audit_report.xlsx", index=False, engine='openpyxl')
    print("Files successfully exported!")
    
    # NEW: Write history execution log to SQLite
    log_audit_session(sample_query, doc_a, doc_b, structured_data.audit_records)
