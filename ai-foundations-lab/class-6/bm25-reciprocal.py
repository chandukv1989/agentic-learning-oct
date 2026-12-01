# Step 2: Global Setup & The Executive Dataset
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

print("="*60)
print(" INITIATING HYBRID SEARCH ENGINE (RRF) ")
print("="*60)

# Secure Authentication: GEMINI_API_KEY comes from ai-foundations-lab/.env (git-ignored)
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# Initialize the Embedder for the Dense Engine
embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# 1. The Dataset (Executive Business News)
# Document 2 contains our exact needle. Document 1 is a semantic distractor.
mock_news_data = [
    "Q4 Financial Overview: Income pushbacks observed due to late client payments.",
    "URGENT: Project Alpha budget overrun flagged under Invoice #INV-2023-99X.",
    "IT Support Ticket: The email server is experiencing delays routing the budget.",
    "General HR Update: Remote work policies extended through Q4."
]

# Convert strings to LangChain Document objects
docs = [Document(page_content=text) for text in mock_news_data]

# Step 3: Initializing the Dual Engines
print("[System] Initializing Dense Vector Engine (FAISS)...")

# Engine A: The Semantic Profiler
# We embed the documents into the 768-dimensional hypersphere
vectorstore = FAISS.from_documents(docs, embedder)
faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

print("[System] Initializing Sparse Keyword Engine (BM25)...")

# Engine B: The Fingerprint Analyst
# We build a local statistical index based on Term Frequency
bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 2

print("[System] Both engines online and awaiting fusion.")

# Step 4: The Reciprocal Rank Fusion Execution
print("\n[System] Fusing Engines via Reciprocal Rank Fusion (RRF)...")

# The weights parameter allows us to bias the RRF algorithm.
# Setting it to [0.5, 0.5] weights the Dense and Sparse engines equally.
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever],
    weights=[0.5, 0.5]
)

print("[System] Hybrid Search Online. Commencing Stress Test...\n")

# --- EXECUTION STRESS TEST ---
# We are asking a query that requires BOTH a conceptual understanding of
# "budget overruns" AND the exact string match for the invoice number.

hybrid_query = "Find the exact budget overrun details for Invoice #INV-2023-99X."

print(f"User Query: '{hybrid_query}'\n")

# The single invoke() call triggers both databases and runs the math.
fused_results = ensemble_retriever.invoke(hybrid_query)

print("="*40)
print(" RRF FINAL RANKINGS ")
print("="*40)

for i, doc in enumerate(fused_results):
    print(f"\n--- Rank {i+1} ---")
    print(doc.page_content)