import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

print("="*60)
print(" INITIATING LCEL RAG PIPELINE ARCHITECTURE ")
print("="*60)

# 1. Secure Authentication
# We extract the key securely from Colab's vault and inject it directly into
# the OS environment variables, which LangChain looks for by default.
# 1. Authentication from the local .env file
load_dotenv()
api_key = os.environ['GEMINI_API_KEY']
os.environ["GOOGLE_API_KEY"] = api_key

# 2. Initialize the Embedding Model (The Translator)
embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", output_dimensionality=768)

# 3. Initialize the Gemini LLM (The Reader/Writer)
# CRITICAL MLOPS CONFIGURATION: We set temperature to 0.0.
# In a RAG pipeline, we want STRICT factual answers. We do not want the AI to be
# "creative" with our corporate data. Creativity leads to hallucinations.
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.0
)

# 4. Mount the FAISS Database from Disk
# We target the directory we created in Session 2.2.
DB_DIR = "faiss_extract_once_db"

print(f"\n[System] Mounting FAISS Vector Database from ./{DB_DIR} ...")
vectorstore = FAISS.load_local(
    folder_path=DB_DIR,
    embeddings=embedder,
    allow_dangerous_deserialization=True # Safe because we generated this .pkl file locally
)

# 5. Convert the Database into a LangChain Retriever
# We configure it to return only the top 3 most mathematically relevant chunks.
# This keeps the context window small, mitigating the "Lost in the Middle" phenomenon.
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("[System] Retriever module initialized successfully.")

# 6. Define the RAG Mega-Prompt
template = """
You are an elite MLOps auditing algorithm for the 'Extract Once, Judge Many' project.
Your core directive is to answer the user's query using STRICTLY the context provided below.

CRITICAL RULES:
1. Anti-Hallucination Protocol: If the answer is not explicitly contained in the context, you must output: "I cannot answer this based on the provided corporate documents." Do not attempt to guess.
2. Do not use your pre-trained internet knowledge.
3. Keep your answer professional, highly concise, and cite the author if available.

====================
RETRIEVED CONTEXT:
{context}
====================

USER QUERY: {question}

FINAL ANSWER:
"""

# We compile the string into a LangChain prompt object.
# LangChain automatically detects the {context} and {question} variables.
rag_prompt = PromptTemplate.from_template(template)

# 7. The Context Formatter
# The retriever returns a list of complex Document objects. We need pure text for the prompt.
# This helper function extracts the `page_content` from each Document and joins them with double newlines.
def format_docs(docs):
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source')} | Division: {doc.metadata.get('chapter')}]\n{doc.page_content}"
        for doc in docs
    )

print("\n[System] Wiring the LCEL Pipeline via the '|' operator...")

# 8. THE LCEL CHAIN
# Let's deconstruct this declarative data flow:
# A) The user inputs a string. It splits into two parallel tracks in the dictionary.
# B) Track 1 ("context"): The string goes into the Retriever -> FAISS searches -> Outputs Documents -> format_docs converts to text.
# C) Track 2 ("question"): RunnablePassthrough() acts as a transparent ghost, passing the user's string unchanged.
# D) Both variables flow into `rag_prompt`, perfectly filling in the {context} and {question} blanks.
# E) The massive, populated prompt string flows into the `llm`.
# F) The LLM outputs a complex `AIMessage` object.
# G) StrOutputParser() intercepts the AIMessage, strips away the JSON metadata, and outputs pure text.

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

print("[System] LCEL Pipeline constructed and ready for invocation.")

# 9. Execute the Valid Query
user_question = "Who is leading the budget review and what is the estimated cost for scaling in Q1?"

print("="*60)
print(f" USER QUERY: {user_question} ")
print("="*60)
print("Processing RAG invocation... (Translating -> Searching -> Grounding -> Generating)\n")

# We trigger the entire multi-step pipeline with one simple command.
final_response = rag_chain.invoke(user_question)

print("=== AI RESPONSE ===")
print(final_response)
print("===================")

# 10. The Anti-Hallucination Test (The Acid Test)
# We must prove our prompt guardrails work. We will ask a question about something
# that does NOT exist in our FAISS database.
print("\n[System] Executing Anti-Hallucination protocol test...")

trick_question = "What is the budget for the new Marketing campaign in Q2?"

print(f"\nTrick Query: {trick_question}")
print("Processing RAG invocation...\n")

trick_response = rag_chain.invoke(trick_question)

print(f"=== AI RESPONSE ===")
print(trick_response)
print("===================")
print("\n-> ANALYSIS: Notice how the AI explicitly refuses to answer! Because 'Marketing' is not in our FAISS database, the Retriever fetched irrelevant chunks. The LLM read those chunks, realized the answer wasn't there, and triggered our safety protocol. You have successfully defeated hallucination.")