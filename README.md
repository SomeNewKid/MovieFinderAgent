# Movie Finder Agent

Movie Finder Agent is a small Python command-line sample for exploring
retrieval augmented generation with IBM's BeeAI framework. It embeds a set of
local Markdown movie summaries in ChromaDB, then lets a BeeAI agent call a
semantic-search tool to answer natural-language movie questions.

> [!WARNING]
> This is an experimental project and should not be considered production-ready.

The project was created to test a compact RAG workflow with a local embedding
model, a local vector store, and a local Ollama-backed language model. The movie
collection is intentionally small so the retrieval behavior stays visible.

## What It Does

The repository includes 20 Markdown movie files in `movies`. Each file has a
short frontmatter metadata section followed by movie details.

The vector-store creation step:

- reads each Markdown file in `movies`
- parses the title and year from frontmatter
- embeds the movie text with `sentence-transformers/all-MiniLM-L6-v2`
- stores the movie body, metadata, and embedding in a local ChromaDB collection

The agent step:

- accepts a natural-language movie question
- ensures the ChromaDB collection exists
- asks the BeeAI agent to use the movie retrieval tool
- performs a semantic search and returns the single best matching movie
- prints the agent's answer based on that retrieved movie

For example, a query about a slacker getting mixed up in a kidnapping plot should
retrieve `The Big Lebowski`.

## Requirements

- Python 3.11.
- PowerShell on Windows.
- Ollama installed and running.
- The local Ollama model used by `src/movie_finder_agent/agent.py`:

```powershell
ollama pull granite3.3:8b
```

The first embedding run may download the local Sentence Transformers model.

## Setup

Create the virtual environment and install the project with development
dependencies:

```powershell
.\scripts\setup-dev.ps1
```

The setup script expects Python 3.11 at the path configured in
`scripts\setup-dev.ps1`.

## Creating The Vector Store

Create or update the local ChromaDB vector store from the repository root:

```powershell
.\.venv\Scripts\python.exe -m movie_finder_agent.vector_store_creation
```

The generated vector store is written under:

```text
data/chroma
```

The project treats this as a proof-of-concept build step rather than a full
document synchronization system.

## Running

Run the agent from the repository root:

```powershell
.\.venv\Scripts\python.exe -m movie_finder_agent "In what movie does a slacker get involved in a kidnapping?"
```

The agent uses the retrieval tool to find one matching movie document, then
answers from that retrieved context.

## Development Checks

Run formatting, linting, type checking, and tests:

```powershell
.\scripts\check.ps1
```

This runs:

- `ruff format .`
- `ruff check .`
- `pyright`
- `pytest`

## Project Structure

```text
movies/
  *.md                      Source movie documents with frontmatter metadata

src/movie_finder_agent/
  __main__.py               Package entry point for python -m movie_finder_agent
  agent.py                  BeeAI agent setup and command-line entry point
  embeddings.py             Sentence Transformers model loader
  models.py                 Shared dataclasses
  retrieval.py              ChromaDB semantic-search tool
  vector_store_creation.py  Markdown parsing and ChromaDB population

tests/
  test_smoke.py

scripts/
  setup-dev.ps1
  check.ps1
```

## Notes

This project is a RAG learning exercise, not a general-purpose movie search
engine. The movie documents are local, static, and deliberately few in number.
The vector store is created from scratch as needed rather than maintained by a
document management pipeline.

Agent behavior and final wording can vary between runs because the answer is
model-driven. Retrieval is constrained to a single best matching movie so a
small local model receives only a limited amount of context.

## Third-Party Notices

This project has direct runtime dependencies on third-party Python packages,
including `beeai-framework`, `chromadb`, and `sentence-transformers`. See each
package's PyPI license metadata for full license and notice terms.

## License

GNU General Public License v3.0. See the `LICENSE` file for details.
