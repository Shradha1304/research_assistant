
import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from bm25_search import build_bm25_index, search_bm25
from generator import (
    MODEL_NAME as GEMINI_MODEL_NAME,
    get_client as get_gemini_client,
    stream_answer,
)
from reranker import RERANKER_MODEL_NAME, load_reranker, rerank_results

# ==================================================
# 1. CONFIGURATION
# ==================================================

INDEX_PATH = Path("data/index/research.faiss")
METADATA_PATH = Path("data/index/research_metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
SEMANTIC_TOP_K = 8
BM25_TOP_K = 6
RRF_TOP_K = 8
RERANK_CANDIDATES = 8
FINAL_TOP_K = 4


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

    try:
        model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    except OSError:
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

def semantic_search(question, model, index, chunks, top_k=SEMANTIC_TOP_K):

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
        chunks,
        top_k=BM25_TOP_K
    )

    # 3. Combine rankings using RRF
    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        top_k=RRF_TOP_K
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


def normalize_question(question):
    return " ".join(question.lower().split())


def display_sources(results):
    if not results:
        return
    print("\nSOURCES:")
    for rank, result in enumerate(results, start=1):
        metadata = result.get("metadata", {})
        page = metadata.get("page", "N/A")
        dataset = metadata.get("dataset")
        score = result.get("reranker_score")
        label = f"Page {page}"
        if dataset:
            label += f", Dataset {dataset}"
        extra = f"rerank={score:.4f}" if score is not None else result.get("retrieval_method", "N/A")
        if result.get("retrieval_method") == "exact_dataset_metadata":
            extra += ", exact match"
        print(f"  [{rank}] {label} | {result['chunk_id']} ({extra})")


def main():

    t_start = time.perf_counter()
    print("Loading retrieval components...", flush=True)

    t0 = time.perf_counter()
    index, chunks, model = load_components()
    t_core = time.perf_counter() - t0
    print(f"FAISS + embedding model loaded in {t_core:.2f}s (total chunks: {len(chunks)}).")

    t0 = time.perf_counter()
    bm25 = build_bm25_index(chunks)
    t_bm25 = time.perf_counter() - t0
    print(f"BM25 index built in {t_bm25:.3f}s.")

    t0 = time.perf_counter()
    print(f"Loading Cross-Encoder ({RERANKER_MODEL_NAME})...", flush=True)
    reranker = load_reranker(RERANKER_MODEL_NAME)
    t_ce = time.perf_counter() - t0
    print(f"Cross-Encoder loaded once in {t_ce:.2f}s.")

    gemini_client = get_gemini_client()
    print(f"Gemini client ready (model: {GEMINI_MODEL_NAME}).")
    print(f"Total startup time: {time.perf_counter() - t_start:.2f}s")

    print("\nHybrid research assistant ready!")
    print(f"Pipeline: FAISS({SEMANTIC_TOP_K}) + BM25({BM25_TOP_K}) -> RRF({RRF_TOP_K}) -> Cross-Encoder({RERANK_CANDIDATES}->{FINAL_TOP_K}) -> Gemini (streaming)")
    print("Commands: 'clear' to clear answer cache, 'exit' to stop.")

    answer_cache = {}

    while True:

        question = input("\nEnter your research question: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        if question.lower() == "clear":
            answer_cache.clear()
            print("Answer cache cleared.")
            continue

        cache_key = normalize_question(question)
        if cache_key in answer_cache:
            cached = answer_cache[cache_key]
            print("\n" + "=" * 70)
            print("RESEARCH ASSISTANT ANSWER (CACHED)")
            print("=" * 70)
            print(cached["answer"])
            display_sources(cached["results"])
            print("\n[TIMING] Cache hit: 0.000s")
            print("=" * 70)
            continue

        t_query_start = time.perf_counter()

        # Step 1: Hybrid retrieval
        t0 = time.perf_counter()
        retrieved_results = retrieve(
            question, model, index, bm25, chunks
        )
        t_retrieve = time.perf_counter() - t0

        # Step 2: Cross-Encoder reranking (capped candidate count)
        t0 = time.perf_counter()
        reranked_results = rerank_results(
            question,
            retrieved_results,
            reranker,
            top_k=FINAL_TOP_K,
            max_candidates=RERANK_CANDIDATES,
        )
        t_rerank = time.perf_counter() - t0

        # Step 3: Stream answer using Gemini
        print("\n" + "=" * 70)
        print("RESEARCH ASSISTANT ANSWER")
        print("=" * 70)

        t_gen_start = time.perf_counter()
        first_token_time = None
        answer_chunks = []

        try:
            for text_delta in stream_answer(
                question, reranked_results, client=gemini_client
            ):
                if first_token_time is None:
                    first_token_time = time.perf_counter() - t_gen_start
                print(text_delta, end="", flush=True)
                answer_chunks.append(text_delta)
            print()
        except Exception as exc:
            print(f"\n[ERROR] Gemini request failed: {type(exc).__name__}: {exc}")
            print("=" * 70)
            continue

        t_generate = time.perf_counter() - t_gen_start
        t_total = time.perf_counter() - t_query_start
        answer = "".join(answer_chunks)

        if answer.strip():
            answer_cache[cache_key] = {
                "answer": answer,
                "results": reranked_results,
            }

        display_sources(reranked_results)
        ttft_str = f"{first_token_time:.2f}s" if first_token_time is not None else "N/A"
        print(
            f"\n[TIMING] Retrieval: {t_retrieve:.3f}s | "
            f"Rerank ({min(len(retrieved_results), RERANK_CANDIDATES)}->{len(reranked_results)}): {t_rerank:.3f}s | "
            f"Gemini TTFT: {ttft_str} | Gemini total: {t_generate:.2f}s | "
            f"Total: {t_total:.2f}s"
        )
        print("=" * 70)


if __name__ == "__main__":
    main()
