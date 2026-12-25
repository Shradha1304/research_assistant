
import os
from dotenv import load_dotenv
from google import genai


# Load environment variables
load_dotenv()

# Retrieve API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )

# Initialise Gemini client
client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.8-flash"


def build_context(retrieved_results):
    context_parts = []

    for result in retrieved_results:
        metadata = result.get("metadata", {})

        page = metadata.get("page", "Unknown")
        chunk_id = result.get("chunk_id", "Unknown")
        dataset = metadata.get("dataset")

        source = f"Page {page}"
        if dataset:
            source += f", Dataset {dataset}"

        context_parts.append(
            f"""
SOURCE: {source}
CHUNK ID: {chunk_id}

CONTENT:
{result["content"]}
"""
        )

    return "\n\n".join(context_parts)


def generate_answer(question, retrieved_results):

    context = build_context(retrieved_results)

    prompt = f"""
You are a research assistant specialising in scientific papers.

Answer the user's question using ONLY the research context provided below.

Instructions:
1. Base every factual claim on the supplied context.
2. Do not introduce information from your general knowledge.
3. If the context does not contain enough evidence, clearly say so.
4. Cite the relevant source using its page number.
5. For dataset-specific information, include the dataset identifier.
6. Distinguish reported findings from your own interpretation.
7. Write clearly and organise the answer logically.

RESEARCH CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
        store=False
    )

    return response.output_text
