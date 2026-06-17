from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MovieDocument:
    title: str
    year: int
    path: Path
    body: str


@dataclass(frozen=True)
class MovieSearchResult:
    title: str
    year: int
    summary: str
