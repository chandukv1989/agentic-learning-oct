import time
import random
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

# ==========================================
# 1. SECURE AUTHENTICATION
# ==========================================
# Retrieve the key from the local .env file
load_dotenv()
api_key = os.environ['GEMINI_API_KEY']

# Initialize the client (Our "Waiter" to the API)
client = genai.Client(api_key=api_key)

# ==========================================
# 2. DEFINING THE EXPONENTIAL BACKOFF FUNCTION
# ==========================================
def generate_with_backoff(prompt_text, max_retries=5):
    """
    Calls the Gemini API. If the server is busy, it waits an
    exponentially increasing amount of time before trying again.
    """
    for attempt in range(max_retries):
        try:
            # Start timer to measure speed
            start_time = time.time()

            # The API Call
            response = client.models.generate_content(
                model='gemini-3.5-flash', # Fast, cost-effective model
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    temperature=0.7, # Balanced creativity
                    top_p=0.9
                )
            )

            # Stop timer
            end_time = time.time()
            duration = end_time - start_time

            # If successful, return the text and the time it took
            return response.text, duration

        except Exception as e:
            print(f"[Warning] Attempt {attempt + 1} failed. Error: {e}")

            # If this was our final attempt, crash gracefully
            if attempt == max_retries - 1:
                print("Max retries reached. Server is unresponsive.")
                raise e

            # EXPONENTIAL BACKOFF MATH:
            # (2 ^ attempt) + a random decimal (jitter) to prevent synchronized crashes
            sleep_time = (2 ** attempt) + random.uniform(0, 1)
            print(f"Waiting {sleep_time:.2f} seconds before retrying...")

            time.sleep(sleep_time)

# ==========================================
# 3. EXECUTING THE CODE
# ==========================================
# Let's test our robust pipeline!
my_prompt = """
Write a short, professional, but slightly humorous welcome message
for my team members Marten, Tony, and Jaymin, who are joining me on
the new 'Extract Once, Judge Many' pipeline project today.
"""

print("Sending request to Google servers...\n")

# Execute function and unpack variables
result_text, time_taken = generate_with_backoff(my_prompt)

# Print results
print("--- AI RESPONSE ---")
print(result_text)
print("-------------------")
print(f"\n[Metrics] Request completed in {time_taken:.2f} seconds.")