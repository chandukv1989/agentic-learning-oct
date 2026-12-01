import instructor
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()
api_key = os.environ['GEMINI_API_KEY']

MODEL = 'gemini-3.5-flash-lite' #gemma-4-26b-a4b-it
client = genai.Client(api_key=api_key)

print("Zero prompt")
print(client.models.generate_content(model=MODEL, contents="print joke about cats").text)

one_shot = "The quick brown fox jumps over the lazy dog."
one_shot_extract = f"Extract animal from this text: {one_shot}"
response = client.models.generate_content(
    model=MODEL,
    contents=one_shot_extract,
    config=types.GenerateContentConfig(
        temperature=0.7,
        top_p=0.9
    )
)
print("one_shot_prompt")
print(response.text)


few_shot = """The quick brown Lion jumps over the lazy Tiger.
Example 1: The quick brown fox jumps over the lazy dog -> Output: fox.
Example 2: The quick brown cheetah over the deer -> Output: cheetah."""
few_shot_extract = f"Extract animal from this text: {few_shot}"
response = client.models.generate_content(
    model=MODEL,
    contents=few_shot_extract,
    config=types.GenerateContentConfig(
        temperature=0.7,
        top_p=0.9
    )
)
print("few_shot_prompt")
print(response.text)

corporate_text = """
MEMO RE: Q4 Scaling
Date: Oct 12, 2026
Written by: Jaymin
We need more cloud budget for the 'Extract Once, Judge Many' pipeline.
The architecture is bottlenecking. Tony and Marten will lead the review.
"""

print("3. CHAIN-OF-THOUGHT OUTPUT:")
cot_prompt = f"""
Analyze the following text to find the primary author.
Think step-by-step. First, identify any names in the text. Second, look for
keywords like 'Written by' or 'From' near those names. Third, declare the author.
Text: {corporate_text}
"""
response_cot = client.models.generate_content(
    model=MODEL, contents=cot_prompt
)
print(response_cot.text)
print("-" * 40)


# ---------------------------------------------------------
# TECHNIQUE 4: MEGA-PROMPT + STRUCTURED JSON (NATIVE GOOGLE GENAI)
# ---------------------------------------------------------
print("4. STRUCTURED JSON OUTPUT (NATIVE PYDANTIC SUPPORT):")

# A. Define the strict Pydantic Data Blueprint
class DocumentMetadata(BaseModel):
    title: str = Field(description="The official title of the document.")
    author: str = Field(description="The name of the employee who wrote it. Use 'UNKNOWN' if missing.")
    summary: str = Field(description="A strict 1-sentence summary of the content.")

# B. Craft the Mega-Prompt
mega_prompt = f"""
You are an expert corporate data extraction algorithm.
CONTEXT: Processing raw text extracted from corporate PDFs.
TASK: Extract the title, author, and a 1-sentence summary based on the provided schema.
RULES: Do not guess. If data is missing, follow the schema instructions exactly.

REAL INPUT:
{corporate_text}
"""

# C. Execute the API Call natively enforcing the Pydantic schema
response_json = client.models.generate_content(
    model=MODEL,
    contents=mega_prompt,
    config=dict(
        response_mime_type="application/json",
        response_schema=DocumentMetadata
    )
)

# D. Parse the native JSON response back into our Pydantic Model
extracted_data = DocumentMetadata.model_validate_json(response_json.text)

# E. The Result is now a Python Object!
print(extracted_data.model_dump_json(indent=2))
print("\n[System] Successfully extracted author directly into Python variable:", extracted_data.author)
print("=== PIPELINE COMPLETE ===")
