from __future__ import annotations

from pathlib import Path

import chromadb

from movie_finder_agent.embeddings import load_embedding_model
from movie_finder_agent.models import MovieDocument

VECTOR_STORE_PATH = "data/chroma"
COLLECTION_NAME = "movies"


def ensure_vector_store() -> None:
    """Ensure that the vector store exists and is populated."""
    client = chromadb.PersistentClient(VECTOR_STORE_PATH)
    collection_names = [collection.name for collection in client.list_collections()]
    if COLLECTION_NAME not in collection_names:
        create_vector_store()


def create_vector_store() -> None:
    """Load all Markdown documents and store embeddings in a vector store."""
    root_directory = Path.cwd()
    movies_directory = root_directory / "movies"
    if not movies_directory.exists():
        raise RuntimeError("Movie directory does not exist.")

    movie_documents = []

    for file in movies_directory.iterdir():
        if not file.is_file():
            continue

        if not file.suffix == ".md":
            continue

        with open(file, encoding="utf-8") as reader:
            content = reader.read()
            movie_document = parse_movie_document(file, content)
            movie_documents.append(movie_document)

    # --- data ---

    ids = []
    metadatas = []
    bodies = []

    for movie_document in movie_documents:
        ids.append(movie_document.path.stem)
        metadatas.append(
            {
                "title": movie_document.title,
                "year": movie_document.year,
                "path": str(movie_document.path),
            }
        )
        bodies.append(movie_document.body)

    # --- embeddings ---

    texts = []
    for movie in movie_documents:
        texts.append(f"{movie.title} ({movie.year})\n\n{movie.body}")

    embedding_model = load_embedding_model()
    embeddings = embedding_model.encode(texts)  # NumPy array
    embedding_lists = embeddings.tolist()  # Python list, for ChromaDB

    # --- create vector store ---

    client = chromadb.PersistentClient(path=VECTOR_STORE_PATH)

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # --- populate vector store ---

    collection.upsert(
        ids=ids, documents=bodies, metadatas=metadatas, embeddings=embedding_lists
    )

    print(f"Stored {len(movie_documents)} movies in {VECTOR_STORE_PATH}.")


def parse_movie_document(path: Path, content: str) -> MovieDocument:
    """Parse a Markdown movie document into metadata and body text."""
    frontmatter, body = _split_frontmatter(content)
    metadata = _parse_frontmatter(frontmatter)

    title = metadata.get("title")
    year = metadata.get("year")

    if not isinstance(title, str):
        raise ValueError(f"{path} is missing a title.")

    if not isinstance(year, int):
        raise ValueError(f"{path} is missing a numeric year.")

    return MovieDocument(title=title, year=year, path=path, body=body)


def _split_frontmatter(content: str) -> tuple[str, str]:
    lines = content.splitlines(keepends=True)
    if not lines:
        raise ValueError("Content was empty.")

    if lines[0].strip() != "---":
        raise ValueError("Markdown file must start with frontmatter")

    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            frontmatter = "".join(lines[1:index])
            body = "".join(lines[index + 1 :]).strip()
            return frontmatter, body

    raise ValueError("Markdown frontmatter missing closing delimiter")


def _parse_frontmatter(frontmatter: str) -> dict[str, object]:
    metadata: dict[str, object] = {}

    lines = frontmatter.splitlines()
    for line in lines:
        if not line.strip():
            continue

        key, separator, value = line.partition(":")
        if not separator:
            raise ValueError(f"Invalid frontmatter line: {line}")

        metadata[key.strip()] = _parse_scaler(value.strip())

    return metadata


def _parse_scaler(value: str) -> object:
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]

    if value.startswith("'") and value.endswith("'"):
        return value[1:-1]

    if value.isdigit():
        return int(value)

    return value


if __name__ == "__main__":
    create_vector_store()
