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

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the PDF and split it into chunks
PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "class-3", "Extract_Once_Audit.pdf")

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()
print(f"PDF loaded: {len(pages)} page(s)")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80
)
chunks = text_splitter.split_documents(pages)
print(f"Split into {len(chunks)} chunks")

for i, chunk in enumerate(chunks):
    print(f"--- chunk {i+1} ---")
    print(chunk.page_content[:120].replace("\n", " "))

# Create VectorStore and Base Retriever
vectorstore = FAISS.from_documents(chunks, embedder)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("Vector Store status: READY")

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Stage 2: Cross-Encoder Initialization
cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
reranker = CrossEncoderReranker(model=cross_encoder_model, top_n=2)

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

# Test Dataset with Ground Truths (matched to Extract_Once_Audit.pdf content)
golden_dataset = [
    {
        "question": "What percentage of scanned PDF documents are failing the OCR pipeline?",
        "ground_truth": "Exactly 15% of scanned PDF documents are failing the OCR pipeline."
    },
    {
        "question": "Why are the OCR failures happening?",
        "ground_truth": "Because of low DPI scans from the legacy branch offices."
    },
    {
        "question": "What is the estimated cost for Q1 scaling and whose approval is required?",
        "ground_truth": "The estimated cost is approximately $45,000 and it requires VP approval by Friday."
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
    print("Error: evaluation_data is empty!")
