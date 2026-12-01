# 1. INSTALLATIONS
import os
import time
import re
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# 1. Secure Authentication
# We extract the key securely from Colab's vault and inject it directly into
# the OS environment variables, which LangChain looks for by default.
# 1. Authentication from the local .env file
load_dotenv()
api_key = os.environ['GEMINI_API_KEY']
os.environ["GOOGLE_API_KEY"] = api_key

# Using Gemini 2.5 Flash
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.0)
embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# --- 3. DATA INGESTION (8 Docs) ---
print("[System] Refreshing Vector Database...")
audit_data = [
    Document(page_content="MLOps Audit Q4: European division legacy branches report a 15% OCR failure rate.", metadata={"id": 1}),
    Document(page_content="Tuesday Review confirmed the 15% spike is due to 'Legacy Scan-X' hardware and firmware v2.1.", metadata={"id": 2}),
    Document(page_content="Jaymin approved a $45,000 emergency budget to upgrade European scanners by Q1 end.", metadata={"id": 3}),
    Document(page_content="OCR failures peak on Tuesdays due to weekly bulk-batch processing of handwritten PDFs.", metadata={"id": 4}),
    Document(page_content="Tony recommends a distributed architecture for handling 500+ PDFs in legacy branches.", metadata={"id": 5}),
    Document(page_content="The 15% error rate is classified as 'Critical' for Banking and Compliance audits.", metadata={"id": 6}),
    Document(page_content="Marten's team is monitoring OCR logs 24/7 until the hardware upgrade is finished.", metadata={"id": 7}),
    Document(page_content="European legacy branches are the only units still using the v2.1 firmware.", metadata={"id": 8})
]

vectorstore = FAISS.from_documents(audit_data, embedder)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# --- 4. STRICT STEP-BACK PROMPT ---
step_back_prompt = ChatPromptTemplate.from_template(
    """You are an expert at world knowledge.
    Paraphrase the following question into a SINGLE, concise, foundational step-back question.
    Output ONLY the question and nothing else. No introductions, no bullet points, no options.

    Original Question: {question}
    Step-Back Question:"""
)
step_back_chain = step_back_prompt | llm | StrOutputParser()

response_prompt = ChatPromptTemplate.from_template(
    """You are an elite MLOps auditor. Answer using ONLY this context.
    Foundational Context: {step_back_context}
    Specific Context: {normal_context}
    Question: {question}
    Final Answer:"""
)

# --- 5. CLEAN RETRIEVAL LOGIC ---
def run_custom_rag(query: str):
    # Step 1: Get Step-back query
    raw_broad_q = step_back_chain.invoke({"question": query})

    # Logic to clean the output
    lines = raw_broad_q.split('\n')
    broad_q = next((line.strip() for line in lines if '?' in line), lines[0].strip())

    print(f"[Debug] Cleaned Broad Query: {broad_q}")

    # Step 2: Specific Retrieval
    n_docs = base_retriever.invoke(query)

    # Step 3: API Cooldown (Increased to 2.5s for safety)
    time.sleep(2.5)

    # Step 4: Broad Retrieval
    sb_docs = base_retriever.invoke(broad_q)

    return {
        "step_back_context": "\n\n".join(d.page_content for d in sb_docs),
        "normal_context": "\n\n".join(d.page_content for d in n_docs),
        "question": query
    }

# --- 6. ASSEMBLY & RUN ---
advanced_chain = RunnableLambda(run_custom_rag) | response_prompt | llm | StrOutputParser()

query = "Why did the OCR failure rate specifically spike to 15% for the legacy branch offices in the European division during the Tuesday review?"

try:
    print("\n--- INITIATING DEEP AUDIT ---\n")
    print(advanced_chain.invoke(query))
except Exception as e:
    print(f"\n[Fatal Error]: {e}")