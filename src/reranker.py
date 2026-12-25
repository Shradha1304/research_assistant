from sentence_transformers import CrossEncoder

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker(model_name=RERANKER_MODEL_NAME, max_length=512):
    """Load the Cross-Encoder model once, preferring the local cache."""
    try:
        return CrossEncoder(
            model_name, max_length=max_length, local_files_only=True
        )
    except OSError:
        return CrossEncoder(model_name, max_length=max_length)


def rerank_results(
    question,
    retrieved_results,
    reranker,
    top_k=5,
    max_candidates=8,
    batch_size=8,
):
    """
    Rerank top candidate chunks using the Cross-Encoder.

    Limits the number of candidates scored for lower latency while always
    preserving exact dataset metadata matches.
    """
    if not retrieved_results:
        return []

    exact_matches = [
        r for r in retrieved_results
        if r.get("retrieval_method") == "exact_dataset_metadata"
    ]
    other_candidates = [
        r for r in retrieved_results
        if r.get("retrieval_method") != "exact_dataset_metadata"
    ]

    remaining_slots = max(0, max_candidates - len(exact_matches))
    candidates = exact_matches + other_candidates[:remaining_slots]

    # Create question-document pairs
    pairs = [
        (question, result["content"])
        for result in candidates
    ]

    # Calculate relevance scores without progress bar overhead
    scores = reranker.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    # Attach scores to retrieved results
    reranked_results = []
    for result, score in zip(candidates, scores):
        updated_result = result.copy()
        updated_result["reranker_score"] = float(score)
        reranked_results.append(updated_result)

    # Sort by Cross-Encoder score
    reranked_results.sort(
        key=lambda x: x["reranker_score"],
        reverse=True,
    )

    selected = reranked_results[:top_k]

    # Ensure exact dataset matches are never dropped from the final top_k
    selected_ids = {r["chunk_id"] for r in selected}
    missing_exact = [
        r for r in reranked_results
        if r.get("retrieval_method") == "exact_dataset_metadata"
        and r["chunk_id"] not in selected_ids
    ]
    if missing_exact:
        keep_count = max(0, top_k - len(missing_exact))
        selected = missing_exact + selected[:keep_count]

    return selected


