import os
import truststore

truststore.inject_into_ssl()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# Setting up API Key and Models
load_dotenv()
api_key = os.environ['GEMINI_API_KEY']
os.environ["GOOGLE_API_KEY"] = api_key

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.0)
embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
judge_llm = llm # LLM assigned for RAGAS evaluation

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

# Audit data for the knowledge base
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

# Create VectorStore and Base Retriever
vectorstore = FAISS.from_documents(audit_data, embedder)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
print("Vector Store status: READY")

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Stage 2: Cross-Encoder Initialization
cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
reranker = CrossEncoderReranker(model=cross_encoder_model, top_n=3)

# Defining Contextual Compression Retriever
compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=base_retriever
)

# RAG Chain Setup
template = """Answer the question based ONLY on the following context:
{context}

Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(template)

advanced_rerank_chain = (
    {"context": compression_retriever, "question": lambda x: x}
    | prompt
    | llm
    | StrOutputParser()
)
print("Rerank Chain status: READY")

# Test Dataset with Ground Truths
golden_dataset = [
    {
        "question": "What is the OCR failure rate in European legacy branches?",
        "ground_truth": "The OCR failure rate is 15%."
    },
    {
        "question": "Why do OCR failures peak on Tuesdays?",
        "ground_truth": "Due to weekly bulk-batch processing of handwritten PDFs."
    },
    {
        "question": "What is the codename for the upgrade project?",
        "ground_truth": "The project codename is 'Project Vision'."
    }
]

# Dictionary to store results for RAGAS
evaluation_data = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

print("Running pipeline on Golden Dataset...")

for item in golden_dataset:
    query = item["question"]

    # Retrieve relevant documents
    retrieved_docs = compression_retriever.invoke(query)
    context_list = [doc.page_content for doc in retrieved_docs]

    # Generate response
    response = advanced_rerank_chain.invoke(query)

    # Append to evaluation set
    evaluation_data["question"].append(query)
    evaluation_data["contexts"].append(context_list)
    evaluation_data["answer"].append(response)
    evaluation_data["ground_truth"].append(item["ground_truth"])

print(f"Data generation complete: {len(evaluation_data['question'])} samples.")


from datasets import Dataset
from ragas import evaluate
# Naye objects import karo
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision
)

# 1. Intialize the metrics here(Ye hai main fix)
# Inhe objects banalo taaki TypeError na aaye
faithfulness_obj = Faithfulness()
answer_relevancy_obj = AnswerRelevancy()
context_precision_obj = ContextPrecision()

if len(evaluation_data["question"]) > 0:
    ragas_dataset = Dataset.from_dict(evaluation_data)

    print("\n[System] Calculating RAGAS Metrics with Initialized Objects...")

    results = evaluate(
        dataset=ragas_dataset,
        metrics=[
            faithfulness_obj,
            answer_relevancy_obj,
            context_precision_obj
        ],
        llm=judge_llm,
        embeddings=embedder
    )

    import pandas as pd
    results_df = results.to_pandas()
    print(results_df.to_string())
else:
    print("❌ Error: evaluation_data is empty!")