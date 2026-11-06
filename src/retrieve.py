import logging
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_DIR = ROOT_DIR / "vectorstore"

COLLECTION_NAME = "retention_knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load the embedding model once per process (slow: reads weights from disk)."""
    logger.info("Loading embedding model %s", EMBEDDING_MODEL)
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _get_client() -> chromadb.ClientAPI:
    """Open the persistent ChromaDB client once per process."""
    return chromadb.PersistentClient(path=str(VECTORSTORE_DIR))


def _get_collection():
    """Fetched on every call (cheap), so a re-indexed collection is never stale."""
    try:
        return _get_client().get_collection(COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            "Knowledge base not found. Run "
            "'python src/index_documents.py' first."
        ) from exc


def warm_up() -> None:
    """Load the embedding model and open the client ahead of the first question.
    Does not touch the collection, so it is safe even before indexing."""
    _get_model()
    _get_client()


def retrieve_documents(
    question: str,
    top_k: int = 3,
) -> list[dict]:
    """Retrieve relevant retention-policy passages for a question."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    collection = _get_collection()
    count = collection.count()

    if count == 0:
        return []

    query_embedding = _get_model().encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    matches = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        matches.append({
            "text": document,
            "source": metadata["source"],
            "page": metadata["page"],
            "distance": float(distance),
        })

    return matches


if __name__ == "__main__":
    question = (
        "What can we do when a customer has a month-to-month "
        "contract and a high risk of churning?"
    )

    print("\n--- Retention Knowledge Search ---")
    print(f"Question: {question}\n")

    matches = retrieve_documents(question, top_k=3)

    if not matches:
        print("No matching passages found.")
    else:
        for index, match in enumerate(matches, start=1):
            print(f"Result {index}")
            print(f"Source: {match['source']}")
            print(f"PDF page: {match['page']}")
            print(f"Distance: {match['distance']:.4f}")
            print(f"Passage: {match['text']}\n")