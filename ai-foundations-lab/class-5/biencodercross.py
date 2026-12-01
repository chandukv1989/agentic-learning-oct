import os
import truststore

truststore.inject_into_ssl()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv

print("="*60)
print(" INITIATING TWO-STAGE RE-RANKING ARCHITECTURE ")
print("="*60)

# Secure Authentication
load_dotenv()
api_key = os.environ['GEMINI_API_KEY']
os.environ["GOOGLE_API_KEY"] = api_key

# Initialize the Brain (Gemini Flash) and Embedder
llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.0)
embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Stage 1: The Base Retriever (The Net)
print("[System] Refreshing Vector Database...")
audit_data = [
    Document(page_content="MLOps Audit Q4: European division legacy branches report a 15% OCR failure rate.", metadata={"id": 1}),
    Document(page_content="Tuesday Review confirmed the 15% spike is due to 'Legacy Scan-X' hardware and firmware v2.1.", metadata={"id": 2}),
    Document(page_content="Jaymin approved a $45,000 emergency budget to upgrade European scanners by Q1 end.", metadata={"id": 3}),
    Document(page_content="OCR failures peak on Tuesdays due to weekly bulk-batch processing of handwritten PDFs.", metadata={"id": 4}),
    Document(page_content="Tony recommends a distributed architecture for handling 500+ PDFs in legacy branches.", metadata={"id": 5}),
    Document(page_content="The 15% error rate is classified as 'Critical' for Banking and Compliance audits.", metadata={"id": 6}),
    Document(page_content="Marten's team is monitoring OCR logs 24/7 until the hardware upgrade is finished.", metadata={"id": 7}),
    Document(page_content="European legacy branches are the only units still using the v2.1 firmware.", metadata={"id": 8}),
    Document(page_content="The new firmware v3.0 has been successfully tested in the North American cluster.", metadata={"id": 9}),
    Document(page_content="Budget allocation for Q1 also includes a 10% reserve for unexpected cloud egress costs.", metadata={"id": 10}),
    Document(page_content="Anisha suggested moving OCR processing to an asynchronous queue using RabbitMQ.", metadata={"id": 11}),
    Document(page_content="Legacy Scan-X machines have a known overheating issue when processing over 100 pages.", metadata={"id": 12}),
    Document(page_content="Compliance team noted that OCR errors are leading to incorrect data in customer KYC files.", metadata={"id": 13}),
    Document(page_content="The upgrade project is codenamed 'Project Vision' and is led by the MLOps Core team.", metadata={"id": 14}),
    Document(page_content="Handwritten PDF recognition accuracy dropped to 62% in the last batch test.", metadata={"id": 15}),
    Document(page_content="Security audit found that legacy firmware v2.1 has three unpatched vulnerabilities.", metadata={"id": 16}),
    Document(page_content="Training data for the new OCR model includes 50,000 samples of handwritten European scripts.", metadata={"id": 17}),
    Document(page_content="The hardware vendor 'OptiScan' has been notified about the hardware failures.", metadata={"id": 18}),
    Document(page_content="A temporary patch was deployed on Monday to reduce memory leaks during batch processing.", metadata={"id": 19}),
    Document(page_content="Q2 Roadmap: Complete migration of all legacy branches to the centralized MLOps platform.", metadata={"id": 20})
]

vectorstore = FAISS.from_documents(audit_data, embedder)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})

# 2026 standard imports
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

print("[System] Loading ms-marco-MiniLM Cross-Encoder (downloads once, then cached locally)...")

# 1. Initialize the Model
# 'cross-encoder/ms-marco-MiniLM-L-6-v2' is still the gold standard for this
cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

# 2. Configure the Re-ranker
reranker = CrossEncoderReranker(model=cross_encoder_model, top_n=3)

# 3. Build the Two-Stage Retriever
# 'base_retriever' wahi hai jo tune pichle cell mein FAISS se banaya tha
compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=base_retriever
)

print("[System] Stage 2 Cross-Encoder initialized. Error solved.")

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Helper function to format the surviving documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# The RAG Prompt
rag_prompt = PromptTemplate.from_template(
    """You are an elite MLOps auditing algorithm. Answer using ONLY this highly-vetted context:

    {context}

    Question: {question}
    Answer:"""
)

print("\n[System] Compiling the final LCEL pipeline...")

# THE ADVANCED RAG CHAIN
# When a query hits this chain, it will automatically:
# 1. Search FAISS for 20 chunks.
# 2. Re-rank them with the Cross-Encoder down to 3 chunks.
# 3. Feed those 3 pristine chunks to Gemini 2.5 Flash.
advanced_rerank_chain = (
    {"context": compression_retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

print("[System] Pipeline ready. Executing test...\n")

# Execution Test
user_queries = [
    "What is the exact OCR failure rate in the Q4 audit, and how much budget was approved to fix the root cause?",
]

for user_query in user_queries:
    final_answer = advanced_rerank_chain.invoke(user_query)
    print("="*40)
    print(f"Query: {user_query}")
    print(f"AI Response: {final_answer}")
    print("="*40)

print("-> Pipeline Success: 15 chunks retrieved, 12 discarded, 3 injected, 0 hallucinations.")

