
import json
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

INDEX_PATH = Path("data/index/research.faiss")
METADATA_PATH = Path("data/index/research_metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


# ==================================================
# 2. LOAD COMPONENTS
# ==================================================

def load_components():

    index = faiss.read_index(str(INDEX_PATH))

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    chunks = metadata["chunks"]

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata counts do not match.")

    model = SentenceTransformer(MODEL_NAME)

    print("Research assistant loaded.")
    print("Indexed vectors:", index.ntotal)

    return index, chunks, model


# ==================================================
# 3. EMBED QUERY
# ==================================================

def embed_query(question, model):

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.ascontiguousarray(
        embedding.astype(np.float32)
    )


# ==================================================
# 4. SEMANTIC RETRIEVAL
# ==================================================

def semantic_search(question, model, index, chunks):

    query_embedding = embed_query(question, model)

    scores, indices = index.search(
        query_embedding,
        TOP_K
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = chunks[int(idx)]

        results.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "retrieval_method": "semantic"
        })

    return results


# ==================================================
# 5. IDENTIFY DATASET IN QUESTION
# ==================================================

def identify_dataset(question):

    match = re.search(
        r"\bdataset\s+([A-H](?:1|2)?)\b",
        question,
        re.IGNORECASE
    )

    if match:
        return match.group(1).upper()

    return None


# ==================================================
# 6. TABLE-AWARE RETRIEVAL
# ==================================================

def retrieve_dataset_table(question, chunks):

    dataset_id = identify_dataset(question)

    if dataset_id is None:
        return None

    for chunk in chunks:

        metadata = chunk["metadata"]

        if (
            metadata.get("content_type") == "table_row"
            and metadata.get("dataset", "").upper() == dataset_id
        ):

            return {
                "score": None,
                "chunk_id": chunk["chunk_id"],
                "content": chunk["content"],
                "metadata": metadata,
                "retrieval_method": "exact_dataset_metadata"
            }

    return None


# ==================================================
# 7. COMBINE RETRIEVAL RESULTS
# ==================================================

def retrieve(question, model, index, chunks):

    semantic_results = semantic_search(
        question,
        model,
        index,
        chunks
    )

    table_result = retrieve_dataset_table(
        question,
        chunks
    )

    combined_results = []

    # Add exact table match first when a dataset is identified.
    if table_result is not None:
        combined_results.append(table_result)

    # Add semantic results without duplicates.
    existing_ids = {
        result["chunk_id"]
        for result in combined_results
    }

    for result in semantic_results:

        if result["chunk_id"] not in existing_ids:

            combined_results.append(result)

            existing_ids.add(result["chunk_id"])

    return combined_results


# ==================================================
# 8. DISPLAY RESULTS
# ==================================================

def display_results(question, results):

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print(f"\nRANK: {rank}")

        if result["score"] is not None:
            print(f"SCORE: {result['score']:.4f}")
        else:
            print("SCORE: Exact metadata match")

        print("RETRIEVAL METHOD:", result["retrieval_method"])

        print("CHUNK ID:", result["chunk_id"])

        print("PAGE:", metadata.get("page", "N/A"))

        print(
            "CONTENT TYPE:",
            metadata.get("content_type", "N/A")
        )

        print("CONTENT:")
        print(result["content"])

        if metadata.get("review_required"):
            print(
                "WARNING: This table chunk contains fields "
                "requiring manual review:",
                metadata.get("review_fields", [])
            )

        print("-" * 70)


# ==================================================
# 9. MAIN
# ==================================================

def main():

    index, chunks, model = load_components()

    print("\nResearch assistant ready!")
    print("Type 'exit' to stop.")

    while True:

        question = input(
            "\nEnter your research question: "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        results = retrieve(
            question,
            model,
            index,
            chunks
        )

        display_results(
            question,
            results
        )


if __name__ == "__main__":
    main()