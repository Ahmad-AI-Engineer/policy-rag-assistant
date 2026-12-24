from __future__ import annotations
import hashlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.embeddings import Embeddings
from openai import OpenAI

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "company_policies")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))
PIPELINE_OWNER = "company-policy-ingestion-v1"

CHROMA_READY_MARKER = Path("/tmp/axiom-policy-ingestion-ready")


class OpenAIEmbeddings(Embeddings):
    """Create document and query vectors with the same OpenAI embedding model."""

    def __init__(
        self,
        api_key: str | None,
        base_url: str,
        model: str,
        dimensions: int,
        timeout: int = 60,
        batch_size: int = 64,
    ) -> None:
        if dimensions <= 0 or batch_size <= 0:
            raise ValueError("Embedding dimensions and batch size must be positive")
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(
                model=self._model, input=batch, encoding_format="float"
            )
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))) or any(
                len(item.embedding) != self._dimensions
                or not all(math.isfinite(value) for value in item.embedding)
                or not any(item.embedding) for item in items
            ):
                raise ValueError("Embedding provider returned invalid indices, dimensions, or values")
            vectors.extend(item.embedding for item in items)
        return vectors

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        return self._embed(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def build_id() -> str:
    path = Path(__file__).resolve().parent / ".build-id"
    return path.read_text(encoding="utf-8").strip() if path.exists() else "local"


def create_embeddings():
    return OpenAIEmbeddings(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url="https://api.openai.com/v1",
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
        timeout=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "64")),
    )


def create_client():
    import chromadb

    return chromadb.HttpClient(
        host=os.getenv("CHROMA_HOST", "localhost"),
        port=int(os.getenv("CHROMA_PORT", "8000")),
        ssl=False,
    )


def ready_collection(client):
    collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
    meta = collection.metadata or {}
    if (
        meta.get("pipeline_owner") != PIPELINE_OWNER
        or meta.get("state") != "complete"
        or meta.get("embedding_model") != EMBEDDING_MODEL
        or meta.get("embedding_dimensions") != EMBEDDING_DIMENSIONS
        or collection.count() != meta.get("chunk_count")
        or not meta.get("chunk_count")
    ):
        raise RuntimeError("Policy collection is not ready. Run ingestion first.")
    return collection

@dataclass(frozen=True)
class Unit:
    text: str
    heading: str


def markdown_units(text: str) -> list[Unit]:
    """Use sentences as semantic units; keep lists and tables as atomic blocks."""
    heading = ""
    units = []
    text = re.sub(r"(?m)^(#{1,6} .+)$", r"\n\n\1\n\n", text)
    for block in re.split(r"\n\s*\n", text.strip()):
        block = block.strip()
        if not block:
            continue
        if re.fullmatch(r"#{1,6} [^\n]+", block):
            heading = block.lstrip("# ")
            units.append(Unit(block, heading))
            continue
        atomic = any(line.lstrip().startswith(("|", "- ", "* ", ">")) for line in block.splitlines())
        parts = [block] if atomic else re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", block)
        units.extend(Unit(part, heading) for part in parts if part)
    return units


def cosine_distance(left: list[float], right: list[float]) -> float:
    denominator = math.sqrt(sum(x * x for x in left) * sum(x * x for x in right))
    if denominator == 0:
        raise ValueError("Semantic embeddings must not be zero vectors")
    return 1 - sum(x * y for x, y in zip(left, right, strict=True)) / denominator


def semantic_chunks(text: str, embeddings, percentile: float = 85, max_chars: int = 1000) -> list[str]:
    """Split at adjacent-context cosine-distance peaks, with a soft size cap.

    Tables/list blocks may exceed the cap to preserve row and column meaning.
    Headings carry into continuations so clauses keep their policy subject.
    """
    if not 0 <= percentile <= 100 or max_chars <= 0:
        raise ValueError("Invalid semantic chunking settings")
    units = markdown_units(text)
    if not units:
        return []
    contexts = [
        unit.heading + "\n" + " ".join(item.text for item in units[max(0, i - 1):i + 2])
        for i, unit in enumerate(units)
    ]
    vectors = embeddings.embed_documents(contexts)
    if len(vectors) != len(units):
        raise ValueError("Missing semantic embeddings")
    distances = [cosine_distance(a, b) for a, b in zip(vectors, vectors[1:])]
    ordered = sorted(distances)
    threshold = ordered[int((len(ordered) - 1) * percentile / 100)] if ordered else math.inf
    chunks = []
    current = ""
    for i, unit in enumerate(units):
        is_heading = unit.text.startswith("#")
        previous_is_heading = i > 0 and units[i - 1].text.startswith("#")
        split = current and not previous_is_heading and (
            is_heading or len(current) + len(unit.text) + 2 > max_chars
            or (i > 0 and distances[i - 1] > threshold)
        )
        if split:
            chunks.append(current)
            current = ""
        if not current and not is_heading and unit.heading:
            current = f"## {unit.heading}"
        current = f"{current}\n\n{unit.text}" if current else unit.text
    if current:
        chunks.append(current)
    return chunks

def load_documents(folder: Path) -> list[tuple[str, str]]:
    documents = [
        (path.relative_to(folder).as_posix(), path.read_text(encoding="utf-8-sig"))
        for path in sorted(folder.rglob("*.md")) if path.is_file()
    ]
    documents = [(name, text) for name, text in documents if text.strip()]
    if not documents:
        raise ValueError(f"No nonempty Markdown documents found in {folder}")
    return documents


def fingerprint(documents, percentile, max_chars) -> str:
    payload = [build_id(), EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, percentile, max_chars, documents]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def ingest(client, embeddings_factory=create_embeddings, folder: Path | None = None) -> int:
    from chromadb.errors import NotFoundError

    folder = folder or Path(os.getenv("INGESTION_DOCS_DIR", "ingestion_docs"))
    documents = load_documents(folder)
    percentile = float(os.getenv("SEMANTIC_BREAKPOINT_PERCENTILE", "85"))
    max_chars = int(os.getenv("SEMANTIC_MAX_CHARS", "1000"))
    signature = fingerprint(documents, percentile, max_chars)
    try:
        existing = client.get_collection(COLLECTION_NAME, embedding_function=None)
    except NotFoundError:
        existing = None
    if existing is not None:
        metadata = existing.metadata or {}
        if metadata.get("pipeline_owner") != PIPELINE_OWNER:
            raise RuntimeError("Refusing to replace a collection not owned by this ingestion pipeline")
        if (metadata.get("fingerprint") == signature and metadata.get("state") == "complete"
                and existing.count() == metadata.get("chunk_count") and existing.count() > 0):
            logger.info("This build is already ingested; skipping all embedding calls")
            return existing.count()

    embeddings = embeddings_factory()
    texts, metadatas, ids = [], [], []
    for source, text in documents:
        title = next((line.lstrip("# ") for line in text.splitlines() if line.startswith("# ")), source)
        # Carry the document notice into every result, including distant sections.
        notice = next((line.lstrip("> ") for line in text.splitlines() if line.startswith(">")), "")
        chunks = semantic_chunks(text, embeddings, percentile, max_chars)
        logger.info("%s: prepared %d semantic chunks", source, len(chunks))
        for number, chunk in enumerate(chunks):
            texts.append(chunk)
            metadatas.append({"source": source, "title": title, "chunk_index": number, "document_notice": notice})
            ids.append(hashlib.sha256(f"{source}:{number}".encode()).hexdigest())

    vectors = embeddings.embed_documents([
        f"{meta['title']}\n\n{text}" for meta, text in zip(metadatas, texts, strict=True)
    ])
    if not texts or len(vectors) != len(texts) or any(
        len(vector) != EMBEDDING_DIMENSIONS or not all(math.isfinite(value) for value in vector)
        or not any(vector) for vector in vectors
    ):
        raise ValueError("Invalid document embedding count, dimensions, or values")

   
    if existing is not None:
        client.delete_collection(COLLECTION_NAME)
    metadata = {
        "pipeline_owner": PIPELINE_OWNER, "state": "building", "build_id": build_id(),
        "fingerprint": signature, "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS, "chunk_count": len(texts),
    }
    collection = client.create_collection(
        COLLECTION_NAME, embedding_function=None, metadata=metadata,
        configuration={"hnsw": {"space": "cosine"}},
    )
    batch_size = min(100, client.get_max_batch_size())
    for start in range(0, len(texts), batch_size):
        end = start + batch_size
        collection.upsert(ids=ids[start:end], documents=texts[start:end],
                          embeddings=vectors[start:end], metadatas=metadatas[start:end])
    if collection.count() != len(texts):
        raise RuntimeError("Ingestion verification failed: unexpected chunk count")
    collection.modify(metadata={**metadata, "state": "complete"})
    logger.info("Ingestion complete: %d files, %d chunks, collection=%s", len(documents), len(texts), COLLECTION_NAME)
    return len(texts)


def start_chroma_and_ingest() -> int:
    """Keep Chroma running and report healthy only after ingestion completes."""
    CHROMA_READY_MARKER.unlink(missing_ok=True)
    process = subprocess.Popen([
        "chroma", "run", "--host", "0.0.0.0", "--port", "8000", "--path", "/data"
    ])

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Chroma exited before ingestion (code {process.returncode})")
            try:
                urllib.request.urlopen("http://localhost:8000/api/v2/heartbeat", timeout=3).read()
                break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Chroma did not become ready within 180 seconds")

        count = ingest(create_client())
        CHROMA_READY_MARKER.touch()
        logger.info("Chroma is ready with %d ingested policy chunks", count)
        return process.wait()
    finally:
        CHROMA_READY_MARKER.unlink(missing_ok=True)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    if sys.argv[1:] == ["--start-chroma"]:
        sys.exit(start_chroma_and_ingest())
    if sys.argv[1:]:
        raise SystemExit("Usage: python ingestion_pipeline.py [--start-chroma]")
    ingest(create_client())
