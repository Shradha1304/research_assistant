
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

CORPUS_PATH = Path(
    "data/processed/unified_chunks.json"
)

INDEX_DIR = Path(
    "data/index"
)

INDEX_PATH = INDEX_DIR / "research.faiss"

METADATA_PATH = INDEX_DIR / "research_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32


# ==================================================
# 2. LOAD UNIFIED CORPUS
# ==================================================

def load_corpus():

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Corpus not found: {CORPUS_PATH}"
        )

    with open(
        CORPUS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:
        raise ValueError("The corpus is empty.")

    for chunk in chunks:

        if not chunk.get("content"):
            raise ValueError(
                f"Empty content in {chunk.get('chunk_id')}"
            )

    print(f"Loaded {len(chunks)} chunks.")

    return chunks


# ==================================================
# 3. LOAD EMBEDDING MODEL
# ==================================================

def load_embedding_model():

    print("\nLoading embedding model...")

    try:
        model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    except OSError:
        model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully.")

    print(
        "Embedding dimensions:",
        model.get_sentence_embedding_dimension()
    )

    return model


# ==================================================
# 4. GENERATE EMBEDDINGS
# ==================================================

def generate_embeddings(chunks, model):

    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # FAISS expects float32 vectors.
    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    embeddings = np.ascontiguousarray(
        embeddings
    )

    print("\nEmbedding generation complete.")

    print("Embedding shape:", embeddings.shape)

    print("Data type:", embeddings.dtype)

    return embeddings


# ==================================================
# 5. BUILD FAISS INDEX
# ==================================================

def build_faiss_index(embeddings):

    print("\nBuilding FAISS index...")

    vector_dimension = embeddings.shape[1]

    # Exact inner-product similarity search.
    index = faiss.IndexFlatIP(
        vector_dimension
    )

    index.add(embeddings)

    print("FAISS index built.")

    print("Number of indexed vectors:", index.ntotal)

    print("Vector dimension:", index.d)

    return index


# ==================================================
# 6. SAVE INDEX AND METADATA
# ==================================================

def save_index(index, chunks):

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save FAISS vector index.
    faiss.write_index(
        index,
        str(INDEX_PATH)
    )

    # Save matching chunk information.
    metadata = {
        "embedding_model": MODEL_NAME,
        "index_type": "IndexFlatIP",
        "normalized_embeddings": True,
        "total_chunks": len(chunks),
        "chunks": chunks
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nFiles saved successfully.")

    print("FAISS index:", INDEX_PATH)

    print("Metadata:", METADATA_PATH)


# ==================================================
# 7. VERIFY SAVED INDEX
# ==================================================

def verify_index():

    print("\nVerifying saved index...")

    loaded_index = faiss.read_index(
        str(INDEX_PATH)
    )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    assert loaded_index.ntotal == metadata["total_chunks"]

    assert loaded_index.d == 384

    print("Index verification successful.")

    print("Vectors:", loaded_index.ntotal)

    print("Dimensions:", loaded_index.d)

    print("Metadata chunks:", len(metadata["chunks"]))


# ==================================================
# 8. MAIN PIPELINE
# ==================================================

def main():

    chunks = load_corpus()

    model = load_embedding_model()

    embeddings = generate_embeddings(
        chunks,
        model
    )

    index = build_faiss_index(
        embeddings
    )

    save_index(
        index,
        chunks
    )

    verify_index()

    print("\nEmbedding and indexing pipeline complete.")


if __name__ == "__main__":
    main()
