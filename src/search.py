
import json
import re
from pathlib import Path

from bm25_search import (
    load_corpus,
    build_bm25_index,
    search_bm25,inspect_bm25_chunk
)
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from reranker import rerank_results, RERANKER_MODEL_NAME
from sentence_transformers import CrossEncoder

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

def semantic_search(question, model, index, chunks,top_k=10):

    query_embedding = embed_query(question, model)

    scores, indices = index.search(
        query_embedding,
        top_k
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
# 5. RECIPROCAL RANK FUSION
# ==================================================

def reciprocal_rank_fusion(
    semantic_results,
    bm25_results,
    k=60,
    top_k=TOP_K
):
    """
    Combine semantic and BM25 rankings using RRF.

    RRF uses ranking positions, not the original
    similarity scores.
    """

    fused_results = {}

    retrieval_lists = [
        ("semantic", semantic_results),
        ("bm25", bm25_results)
    ]

    for method, results in retrieval_lists:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            # Create an entry for a new chunk.
            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "content": result["content"],
                    "metadata": result.get("metadata", {}),
                    "rrf_score": 0.0,
                    "retrieval_method": "hybrid",
                    "source_ranks": {}
                }

            # Add this retrieval system's RRF contribution.
            fused_results[chunk_id]["rrf_score"] += (
                1 / (k + rank)
            )

            # Remember where this chunk appeared.
            fused_results[chunk_id]["source_ranks"][method] = rank

    # Sort by combined RRF score, highest first.
    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]

# ==================================================
# HYBRID RETRIEVAL
# ==================================================

def hybrid_search(question, model, index, bm25, chunks):

    # 1. Semantic retrieval using FAISS
    semantic_results = semantic_search(
        question,
        model,
        index,
        chunks
    )

    # 2. Keyword retrieval using BM25
    bm25_results = search_bm25(
        question,
        bm25,
        chunks
    )

#     inspect_bm25_chunk(
#     "How did AI perform compared with radiologists?",
#     bm25,
#     chunks,
#     "text_page_4_paragraph_6_part_0"
# )
#     print("\n========== CHECKING AUC CHUNK ==========")
#     target_id = "text_page_4_paragraph_6_part_0"

#     for rank, result in enumerate(bm25_results, start=1):
#         if result["chunk_id"] == target_id:
#             print("Found in BM25 at rank:", rank)
#             print("BM25 score:", result["score"])
#             break
#     else:
#         print("AUC chunk is NOT in the BM25 top results.")

#     print("\n========== FAISS RESULTS ==========")
#     for rank, result in enumerate(semantic_results, start=1):
#         print(rank, result["chunk_id"])

#     print("\n========== BM25 RESULTS ==========")
#     for rank, result in enumerate(bm25_results, start=1):
#         print(rank, result["chunk_id"])
    

    # 3. Combine rankings using RRF
    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        top_k=10
    )

    return hybrid_results


# ==================================================
# COMPLETE RETRIEVAL PIPELINE
# ==================================================

def retrieve(question, model, index, bm25, chunks):

    # First, check for an exact dataset match.
    table_result = retrieve_dataset_table(
        question,
        chunks
    )

    # Then perform hybrid retrieval.
    hybrid_results = hybrid_search(
        question,
        model,
        index,
        bm25,
        chunks
    )

    combined_results = []

    # Give exact dataset matches priority.
    if table_result is not None:
        combined_results.append(table_result)

    # Avoid duplicate chunks.
    existing_ids = {
        result["chunk_id"]
        for result in combined_results
    }

    for result in hybrid_results:

        if result["chunk_id"] not in existing_ids:

            combined_results.append(result)

            existing_ids.add(result["chunk_id"])

    return combined_results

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
# 8. DISPLAY RESULTS
# ==================================================


# ==================================================
# DISPLAY RESULTS
# ==================================================

def display_results(question, results):

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    for rank, result in enumerate(results, start=1):

        print(f"\nRANK: {rank}")

        # Display the appropriate score
        if "rrf_score" in result:
            print(
                "RRF SCORE:",
                round(result["rrf_score"], 6)
            )

            print(
                "SOURCE RANKS:",
                result.get("source_ranks", {})
            )
        if "reranker_score" in result:
            print(
                "RERANKER SCORE:",
                round(result["reranker_score"], 4)
            )

        elif result.get("score") is not None:
            print(
                "SCORE:",
                round(result["score"], 4)
            )

        print("CHUNK ID:", result["chunk_id"])

        metadata = result.get("metadata", {})

        print("PAGE:", metadata.get("page", "N/A"))

        print(
            "CONTENT TYPE:",
            metadata.get("content_type", "N/A")
        )

        print(
            "RETRIEVAL METHOD:",
            result.get("retrieval_method", "N/A")
        )

        print("\nCONTENT:\n")
        print(result["content"])

        print("\n" + "-" * 70)

# ==================================================
# 9. MAIN
# ==================================================


def main():

    print("Loading retrieval components...")

    index, chunks, model = load_components()

    print("FAISS index loaded.")
    print("Total chunks:", len(chunks))

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("BM25 index built successfully.")

    print("\nHybrid research assistant ready!")
    print("Retrieval: FAISS + BM25 + RRF")
    print("Type 'exit' to stop.")

    print("\nLoading Cross-Encoder...")
    reranker = CrossEncoder(RERANKER_MODEL_NAME)
    print("Cross-Encoder loaded successfully.")

    while True:

        question = input(
            "\nEnter your research question: "
        ).strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        # Stage 1: Hybrid retrieval
        retrieved_results = retrieve(
            question, model, index, bm25, chunks
        )

        # Stage 2: Cross-Encoder reranking
        reranked_results = rerank_results(
            question,
            retrieved_results,
            reranker,
            top_k=5
        )

        # Display final results
        display_results(question, reranked_results)


if __name__ == "__main__":
    main()
