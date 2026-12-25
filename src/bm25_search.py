
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "unified_chunks.json"
)

TOP_K = 5


# ==================================================
# 2. LOAD CORPUS
# ==================================================

def load_corpus():

    with open(
        CORPUS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    return chunks


# ==================================================
# 3. TOKENIZATION
# ==================================================

def tokenize(text):
    """
    Convert text into lowercase word tokens.

    Keep decimal numbers such as 0.840 intact.
    """

    return re.findall(
        r"\b[a-zA-Z0-9]+(?:[.-][a-zA-Z0-9]+)*\b",
        text.lower()
    )


# ==================================================
# 4. BUILD BM25 INDEX
# ==================================================

def build_bm25_index(chunks):

    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25


# ==================================================
# 5. SEARCH
# ==================================================


def search_bm25(question, bm25, chunks, top_k=TOP_K):

    query_tokens = tokenize(question)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1]

    results = []

    for index in ranked_indices:

        # Ignore zero or negative scores.
        # These are not useful candidates for this baseline.
        if scores[index] <= 0:
            continue

        chunk = chunks[int(index)]

        results.append({
            "rank": len(results) + 1,
            "score": float(scores[index]),
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "retrieval_method": "bm25"
        })

        if len(results) >= top_k:
            break

    return results


# ==================================================
# 6. DISPLAY RESULTS
# ==================================================

def display_results(question, results):

    print("\n" + "=" * 70)
    print("BM25 SEARCH RESULTS")
    print("=" * 70)

    print(f"\nQUESTION: {question}")

    for result in results:

        print("\n" + "-" * 70)

        print("RANK:", result["rank"])
        print("BM25 SCORE:", round(result["score"], 4))
        print("CHUNK ID:", result["chunk_id"])
        print("PAGE:", result["page"])
        print("CONTENT TYPE:", result["content_type"])
        print("CONTENT:")
        print(result["content"])


def inspect_bm25_chunk(
    question,
    bm25,
    chunks,
    target_chunk_id
):

    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)

    for i, chunk in enumerate(chunks):

        if chunk["chunk_id"] == target_chunk_id:

            print("\n========== BM25 CHUNK INSPECTION ==========")

            print("Chunk ID:", target_chunk_id)
            print("BM25 score:", float(scores[i]))
            print("Query tokens:", query_tokens)

            print("\nChunk content:")
            print(chunk["content"])

            print("\n===========================================")

            return

    print("Chunk not found.")



# ==================================================
# 7. MAIN
# ==================================================

def main():

    print("Loading unified corpus...")

    chunks = load_corpus()

    print("Total chunks:", len(chunks))

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("BM25 index built successfully.")

    print("\nEnter your research question.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nQuestion: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = search_bm25(
            question,
            bm25,
            chunks
        )

        display_results(
            question,
            results
        )


if __name__ == "__main__":
    main()
