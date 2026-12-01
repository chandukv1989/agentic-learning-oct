import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from dotenv import load_dotenv

# Fetch the API key from the local .env file
load_dotenv()
api_key = os.environ['GEMINI_API_KEY']

# Initialize the Embedding Model (NOT a chat model!)
embedder = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key,
    output_dimensionality=768
)

print("[System] 768-Dimensional Google Embedding Model Initialized Successfully.")

# Define our text data
s1 = "Tony and Marten are scaling the data pipeline to handle more corporate PDFs."
s2 = "The engineering team is upgrading the document ingestion architecture to increase throughput."
s3 = s1 + " " + s1 + " " + s1 + " " + s1 + " " + s1  # Artificial length inflation
s4 = "The client was incredibly happy with the new chocolate cake recipe."
s5 = "Tony and Marten are NOT scaling the data pipeline."

print("Translating human text into mathematical vectors via API...\n")

# Convert text to vectors
v1 = np.array(embedder.embed_query(s1))
v2 = np.array(embedder.embed_query(s2))
v3 = np.array(embedder.embed_query(s3))
v4 = np.array(embedder.embed_query(s4))
v5 = np.array(embedder.embed_query(s5))

# Inspect the raw math
print(f"Total Dimensions per vector: {len(v1)}")
print(f"Sample of Vector 1 (first 5 dims): {v1[:5]}\n")

def calc_cosine(vec_a, vec_b):
    """Calculates Cosine Similarity (Angle). Returns -1.0 to +1.0."""
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return dot_product / (norm_a * norm_b)

def calc_euclidean(vec_a, vec_b):
    """Calculates Euclidean Distance (Straight Line). Returns 0 to Infinity (lower is closer)."""
    return np.linalg.norm(vec_a - vec_b)

print("="*60)
print(" SEMANTIC SEARCH ALGEBRA LABORATORY ")
print("="*60 + "\n")

# ---------------------------------------------------------
# TEST A: SYNONYM UNDERSTANDING
# ---------------------------------------------------------
print("TEST A: Pipeline (v1) vs Engineering Upgrades (v2)")
print(f"  Cosine Similarity: {calc_cosine(v1, v2):.4f}  <-- High score! Meaning is captured.")
print(f"  Euclidean Dist:    {calc_euclidean(v1, v2):.4f}\n")

# ---------------------------------------------------------
# TEST B: THE LENGTH ILLUSION (MAGNITUDE)
# ---------------------------------------------------------
print("TEST B: Pipeline (v1) vs Long Pipeline Document (v3)")
print(f"  Cosine Similarity: {calc_cosine(v1, v3):.4f}  <-- Perfect! It ignores the length.")
print(f"  Euclidean Dist:    {calc_euclidean(v1, v3):.4f}  <-- FAILS! The distance is massive because v3 is so long.\n")

# ---------------------------------------------------------
# TEST C: UNRELATED NOISE
# ---------------------------------------------------------
print("TEST C: Pipeline (v1) vs Chocolate Cake (v4)")
print(f"  Cosine Similarity: {calc_cosine(v1, v4):.4f}  <-- Low score. Mathematically unrelated.")
print(f"  Euclidean Dist:    {calc_euclidean(v1, v4):.4f}\n")

# ---------------------------------------------------------
# TEST D: THE NEGATION EDGE CASE
# ---------------------------------------------------------
print("TEST D: Pipeline (v1) vs NOT Pipeline (v5)")
print(f"  Cosine Similarity: {calc_cosine(v1, v5):.4f}")
print("  -> ANALYSIS: Notice this score! It is very high, even though they mean opposite things.")
print("  -> WHY? Because both sentences are heavily discussing 'Tony', 'Marten', and 'Pipelines'.")
print("  -> In high-dimensional space, they are in the exact same 'neighborhood'.")
print("  -> Takeaway: Basic Cosine search struggles with negation. This is why LLMs are needed to read the chunks later!")
print("="*60)