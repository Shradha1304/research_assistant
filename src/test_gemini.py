
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env
load_dotenv()

# Retrieve API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

# Initialise Gemini client
client = genai.Client(api_key=api_key)

print("Connecting to Gemini...")

# Send a test request
response = client.interactions.create(
    model="gemini-3.8-flash",
    input="Explain Retrieval-Augmented Generation in two sentences.",
    store=False
)

print("\n========== GEMINI RESPONSE ==========\n")
print(response.output_text)
