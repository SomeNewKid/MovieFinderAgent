from __future__ import annotations

import chromadb
from beeai_framework.tools import tool

from movie_finder_agent.embeddings import load_embedding_model
from movie_finder_agent.models import MovieSearchResult
from movie_finder_agent.vector_store_creation import COLLECTION_NAME, VECTOR_STORE_PATH


@tool
def find_best_matching_movie(query: str) -> MovieSearchResult:
    """
    Find the single best matching movie for a natural languge query.

    Args:
        query (str): the user's natural language query

    Returns:
        (MovieSearchResult): an object with the movie's title, year, and summary
    """
    if not query.strip():
        raise ValueError("Query must not be empty")

    embedding_model = load_embedding_model()
    query_embedding = embedding_model.encode(query)
    query_embedding_list = query_embedding.tolist()

    client = chromadb.PersistentClient(VECTOR_STORE_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    results = collection.query(
        query_embeddings=[query_embedding_list],
        n_results=1,
    )

    return _parse_single_result(results)


def _parse_single_result(results) -> MovieSearchResult:
    documents = results["documents"]
    metadatas = results["metadatas"]

    if not documents or not documents[0]:
        raise RuntimeError("No matching movie was found.")

    summary = documents[0][0]
    metadata = metadatas[0][0]

    title = metadata["title"]
    year = metadata["year"]

    if not isinstance(title, str):
        raise RuntimeError("Movie result metadata was missing a title.")

    if not isinstance(year, int):
        raise RuntimeError("Movie result metadata was missing a year.")

    return MovieSearchResult(title=title, year=year, summary=summary)
