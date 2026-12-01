from fpdf import FPDF
import os

# Initialize the PDF generator
pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=12)

# We define a simulated corporate report spanning multiple topics
report_text = """
Extract Once, Judge Many - Q4 Infrastructure Report
Document ID: DOC-99482
Date: November 2026

--- SECTION 1: INGESTION BOTTLENECKS ---
Over the past quarter, we have seen significant bottlenecks in the data ingestion phase.
Tony has proposed moving to a distributed architecture to handle the load. The current
single-node setup is failing when we attempt to process more than 500 PDFs per hour.

--- SECTION 2: COMPLIANCE AND OCR ---
In terms of compliance, Marten noted a critical issue during the Tuesday review.
Exactly 15% of our scanned PDF documents are failing the OCR (Optical Character Recognition) pipeline
because of low DPI scans from the legacy branch offices. We must address this before scaling
the pipeline to the European division.

--- SECTION 3: BUDGET ALLOCATION ---
Jaymin is leading the budget review for these necessary infrastructure upgrades.
The estimated cost for Q1 scaling will be approximately $45,000. Because this exceeds
the standard departmental threshold, it will require VP approval by Friday.
"""

# Write the text to the PDF and save it locally in the Colab environment
pdf.multi_cell(0, 10, txt=report_text)
file_name = "Extract_Once_Audit.pdf"
pdf.output(file_name)

print(f"[System] Dummy PDF '{file_name}' generated successfully. Ready for ingestion.")


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("\n" + "="*50)
print(" STARTING LANGCHAIN INGESTION PIPELINE ")
print("="*50 + "\n")

# ---------------------------------------------------------
# PHASE 1: LOAD THE DOCUMENT
# ---------------------------------------------------------
# PyPDFLoader parses the PDF and returns a list of Document objects (one per page)
loader = PyPDFLoader("Extract_Once_Audit.pdf")
pages = loader.load()

print(f"[Phase 1] Loaded {len(pages)} page(s) into memory from the PDF.")

# Let's inspect what the raw loader gives us by looking at the first page
print(f"Raw Metadata from Page 1: {pages[0].metadata}")

# ---------------------------------------------------------
# PHASE 2: CONFIGURE THE RECURSIVE SPLITTER
# ---------------------------------------------------------
# We configure our splitter carefully.
# chunk_size: 250 characters is quite small, but perfect for demonstrating the
# overlap in our short dummy document. In production, this is usually 1000-2000.
# chunk_overlap: 50 characters ensures the AI doesn't lose context between cuts.

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=50,
    length_function=len, # We tell it to count characters, not words
    separators=["\n\n", "\n", " ", ""] # Paragraphs first, then lines, then words
)

# ---------------------------------------------------------
# PHASE 3: EXECUTE THE SPLIT
# ---------------------------------------------------------
# We pass our loaded pages into the splitter.
chunks = text_splitter.split_documents(pages)
print(f"[Phase 3] Successfully shattered the document into {len(chunks)} overlapping chunks.\n")

# ---------------------------------------------------------
# PHASE 4: METADATA TAGGING (ENRICHMENT)
# ---------------------------------------------------------
# We iterate through every single chunk. The loader automatically gave them
# 'source' and 'page' metadata, but we need to inject our custom enterprise data.

for i, chunk in enumerate(chunks):
    # Add a unique ID to every chunk
    chunk.metadata['chunk_id'] = f"CHK-{i + 1:03d}"

    # Tag the project name globally
    chunk.metadata['project_name'] = "Extract Once, Judge Many"

    # We can write logic to tag chunks based on their content!
    # If the word "BUDGET" appears in the text, we tag the chapter accordingly.
    if "BUDGET" in chunk.page_content:
        chunk.metadata['category'] = "Financials"
    elif "COMPLIANCE" in chunk.page_content:
        chunk.metadata['category'] = "Legal/Compliance"
    elif "BOTTLENECKS" in chunk.page_content:
        chunk.metadata['category'] = "Engineering"
    else:
        chunk.metadata['category'] = "General Overview"

# ---------------------------------------------------------
# PHASE 5: VERIFYING THE PIPELINE OUTPUT
# ---------------------------------------------------------
print("="*50)
print(" FINAL CHUNK INSPECTION ")
print("="*50)

# We will print out the first 4 chunks to physically see the overlap and the metadata
for chunk in chunks[:4]:
    print(f"\n[{chunk.metadata['chunk_id']}] Category: {chunk.metadata['category']}")
    print("-" * 40)
    print(f"Text Content:\n{chunk.page_content}")
    print("-" * 40)
    print(f"Full Attached Metadata: {chunk.metadata}")

print("\n[System] Pipeline complete. Data is ready for Vector Database insertion.")