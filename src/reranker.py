from sentence_transformers import CrossEncoder

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading Cross-Encoder model...")
reranker = CrossEncoder(RERANKER_MODEL_NAME)
print("Cross-Encoder loaded successfully!")


# question = "How did AI perform compared with radiologists?"

# documents = [
#     """
#     The AUC of the AI system (0.840, 95% CI 0.820 to 0.860)
#     was statistically noninferior to that of the 101 radiologists
#     (0.814, 95% CI 0.787 to 0.841).
#     """,

#     """
#     The average operating point of the radiologists was different
#     across datasets, with specificities ranging from 0.49 to 0.79
#     and sensitivities between 0.76 and 0.84.
#     """,

#     """
#     The study included multiple datasets collected from
#     different countries, vendors and clinical settings.
#     """
# ]


# # Create question-document pairs
# pairs = [(question, document) for document in documents]

# # Calculate relevance scores
# scores = reranker.predict(pairs)

# print("\n========== CROSS-ENCODER SCORES ==========")

# for i, score in enumerate(scores):
#     print(f"\nDocument {i + 1}")
#     print("Score:", float(score))
#     print("Content:", documents[i].strip())


def rerank_results(question, retrieved_results, reranker, top_k=5):

    if not retrieved_results:
        return []

    # Create question-document pairs
    pairs = [
        (question, result["content"])
        for result in retrieved_results
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Attach scores to retrieved results
    reranked_results = []

    for result, score in zip(retrieved_results, scores):
        updated_result = result.copy()
        updated_result["reranker_score"] = float(score)

        reranked_results.append(updated_result)

    # Sort by Cross-Encoder score
    reranked_results.sort(
        key=lambda x: x["reranker_score"],
        reverse=True
    )

    return reranked_results[:top_k]


