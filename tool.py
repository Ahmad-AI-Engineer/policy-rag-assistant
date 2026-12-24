from __future__ import annotations
import json
import logging
import os
import re
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from ingestion_pipeline import create_client, create_embeddings, ready_collection
from prompt import GRADE_RETRIEVAL_PROMPT, REWRITE_QUERY_PROMPT


load_dotenv()

logger = logging.getLogger(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GRADER_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "3"))
RELEVANCE_THRESHOLD = int(os.getenv("RELEVANCE_THRESHOLD", "3"))
GRADE_CONTEXT_CHARS = int(os.getenv("GRADE_CONTEXT_CHARS", "8000"))
OVERVIEW_MAX_CHARS = int(os.getenv("OVERVIEW_MAX_CHARS", "150000"))


embedding_model = create_embeddings()


model = ChatOpenAI(
    model=GRADER_MODEL,
    api_key=OPENAI_API_KEY,
    base_url="https://api.openai.com/v1",
    temperature=0,
    request_timeout=REQUEST_TIMEOUT_SECONDS,
)

client = create_client()


@tool
def rewrite_query(query: str, previous_question: str = "") -> str:
    """Rewrite a user question into a short semantic search query for company documentation.

    Pass previous_question when the question refers to something earlier in the
    conversation, for example "how do I apply for this?", so the reference can be
    resolved into a searchable subject.
    """
    previous = previous_question.strip()
    search_query = str(
        model.invoke(
            REWRITE_QUERY_PROMPT.format(
                query=query.strip(),
                previous_question=previous or "(none)",
            ),
            config={"tags": ["internal"]},
        ).content
    ).strip()
    logger.info("Rewritten query: %s", search_query)
    return search_query


@tool
def search_company_documents(query: str) -> str:
    """Search indexed company documentation and return matching context with sources."""
    search_query = query.strip()
    logger.info("Searching company documentation for query: %s", search_query)
    collection = ready_collection(client)
    query_vector = embedding_model.embed_query(search_query)
    response = collection.query(
        query_embeddings=[query_vector],
        n_results=min(TOP_K_RESULTS, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    documents = response["documents"][0]
    metadatas = response["metadatas"][0]
    distances = response["distances"][0]
    logger.info("Chroma returned %s matches", len(documents))

    context_parts = []
    sources = []
    seen_ids = set(response["ids"][0])
    for document, metadata, distance in zip(documents, metadatas, distances, strict=True):
        metadata = metadata or {}
        chunk_text = str(document or "").strip()
        if not chunk_text:
            continue
        title = str(metadata.get("title", "Untitled Document"))
        source = str(metadata.get("source", ""))
        notice = str(metadata.get("document_notice", ""))
        match_score = 1.0 - float(distance)
        context_parts.append(f"Document Title: {title}\nDocument notice: {notice}\n\nContent:\n{chunk_text}")
        sources.append(f"- {title} (score: {match_score:.3f})" + (f"\n  {source}" if source else ""))

    if re.search(r"\bleave\b", search_query, re.IGNORECASE) and re.search(
        r"\b(policy|policies|benefits|rules|types|overview|documentation)\b",
        search_query, re.IGNORECASE,
    ):
        summary = collection.get(
            where_document={"$contains": "Leave summary"},
            include=["documents", "metadatas"],
        )
        for chunk_id, document, metadata in zip(
            summary["ids"], summary["documents"], summary["metadatas"], strict=True
        ):
            if chunk_id in seen_ids or not document:
                continue
            seen_ids.add(chunk_id)
            metadata = metadata or {}
            title = str(metadata.get("title", "Untitled Document"))
            notice = str(metadata.get("document_notice", ""))
            context_parts.append(
                f"Document Title: {title}\nDocument notice: {notice}\n\nContent:\n{document.strip()}"
            )
            sources.append(f"- {title} (leave summary)")

    if not context_parts:
        return f"Query used\n----------\n{search_query}\n\nNo relevant documents found."

    context = "\n\n".join(context_parts)
    formatted_sources = "\n".join(sources)
    result = f"Query used\n----------\n{search_query}\n\nContext\n-------\n{context}\n\nSources\n-------\n{formatted_sources}"
    logger.info("Retrieved %d policy chunks (%d chars)", len(context_parts), len(result))
    return result


def fetch_all_policy_text() -> str:
    """Return every stored chunk in document order, for whole-handbook summaries."""
    collection = ready_collection(client)
    stored = collection.get(include=["documents", "metadatas"])
    rows = sorted(
        (
            (str((meta or {}).get("source", "")), int((meta or {}).get("chunk_index", 0)), str(text or "").strip())
            for text, meta in zip(stored["documents"], stored["metadatas"], strict=True)
        ),
        key=lambda row: (row[0], row[1]),
    )
    text = "\n\n".join(chunk for _, _, chunk in rows if chunk)
    if len(text) > OVERVIEW_MAX_CHARS:
        logger.warning("Overview context truncated from %d to %d chars", len(text), OVERVIEW_MAX_CHARS)
        text = text[:OVERVIEW_MAX_CHARS]
    logger.info("Fetched %d chunks (%d chars) for overview", len(rows), len(text))
    return text


@tool
def grade_retrieval(query: str, retrieved_chunks: str) -> str:
    """Grade whether retrieved policy chunks are relevant enough to answer the user question."""
    chunks = retrieved_chunks[:GRADE_CONTEXT_CHARS]
    logger.info("Grading %d chars of retrieved policy context", len(chunks))
    raw_grade = str(
        model.invoke(
            GRADE_RETRIEVAL_PROMPT.format(query=query.strip(), chunks=chunks),
            config={"tags": ["internal"]},
        ).content
    ).strip()
    if raw_grade.startswith("```"):
        raw_grade = raw_grade.strip("`").removeprefix("json").strip()

    try:
        parsed = json.loads(raw_grade)
        score = int(parsed.get("score", 0))
        verdict = "SUFFICIENT" if score >= RELEVANCE_THRESHOLD else "RETRY_NEEDED"
        logger.info("Retrieval grade for query '%s': %s/5 -> %s", query, score, verdict)
        return json.dumps(
            {
                "score": score,
                "verdict": verdict,
                "reason": parsed.get("reason", ""),
            }
        )
    except Exception:
        logger.warning("Retrieval grade parse failed: %s", raw_grade)
        return raw_grade
