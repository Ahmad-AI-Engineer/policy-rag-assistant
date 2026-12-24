from __future__ import annotations
import asyncio
import json
import logging
import os
import re
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from prompt import ANSWER_SYSTEM_PROMPT, INTENT_PROMPT, OVERVIEW_SYSTEM_PROMPT, UNKNOWN_ANSWER, build_user_prompt


load_dotenv()

logger = logging.getLogger(__name__)

logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("langgraph").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("openai._base_client").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpcore.connection").setLevel(logging.WARNING)
logging.getLogger("langchain_openai.chat_models._client_utils").setLevel(logging.WARNING)

from tool import fetch_all_policy_text, grade_retrieval, rewrite_query, search_company_documents

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
RELEVANCE_THRESHOLD = int(os.getenv("RELEVANCE_THRESHOLD", "3"))
SESSION_MEMORY_PAIRS = 4
SESSION_MESSAGES: dict[str, list[dict[str, str]]] = {}


chat_model = ChatOpenAI(
    model=OPENAI_CHAT_MODEL,
    api_key=OPENAI_API_KEY,
    base_url="https://api.openai.com/v1",
    temperature=0,
    request_timeout=REQUEST_TIMEOUT_SECONDS,
)


def read_user_question() -> str:
    return input("Enter your query: ").strip()


def _load_session_messages(session_id: str | None) -> list[dict[str, str]]:
    if not session_id:
        return []
    messages = list(SESSION_MESSAGES.get(session_id, []))
    logger.info("Loaded %d previous session messages", len(messages))
    return messages


def _remember_exchange(session_id: str | None, question: str, answer: str) -> None:
    if not session_id:
        return
    messages = SESSION_MESSAGES.setdefault(session_id, [])
    messages.extend(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    )
    del messages[: -SESSION_MEMORY_PAIRS * 2]
    logger.info("Stored session memory: %d messages", len(messages))


def _classify_question(question: str, history: list[dict[str, str]]) -> tuple[str, str]:
    recent = "\n".join(f"{message['role']}: {message['content']}" for message in history[-8:])
    response = chat_model.invoke(
        INTENT_PROMPT.format(history=recent or "(none)", query=question),
        config={"tags": ["internal"]},
    )
    raw = str(response.content).strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    try:
        result = json.loads(raw)
        if result.get("kind") == "overview":
            return "overview", ""
        if result.get("kind") == "other" and isinstance(result.get("answer"), str) and result["answer"].strip():
            return "other", result["answer"].strip()
    except (ValueError, AttributeError):
        logger.warning("Intent response was not valid JSON; treating question as a policy request")
    return "policy", ""


def _previous_question(history: list[dict[str, str]]) -> str:
    return next((item["content"] for item in reversed(history) if item["role"] == "user"), "")


def _retrieve_graded_context(question: str, previous_question: str) -> tuple[str, str] | None:
    rewritten = rewrite_query.invoke({"query": question, "previous_question": previous_question}).strip()
    candidates = [rewritten, question]
    if MAX_RETRIES >= 2:
        candidates.append(f"{question} entitlements eligibility approval procedure")
    tried = set()
    best_context = ""
    best_score = 0
    for search_query in candidates[:MAX_RETRIES + 1]:
        if not search_query or search_query.casefold() in tried:
            continue
        tried.add(search_query.casefold())
        context = search_company_documents.invoke({"query": search_query})
        grade_question = question
        if previous_question and re.search(r"\b(it|this|that|those|these|its)\b", question, re.IGNORECASE):
            grade_question = f"{question} (referring to: {previous_question})"
        raw_grade = grade_retrieval.invoke({"query": grade_question, "retrieved_chunks": context})
        try:
            grade = json.loads(raw_grade)
            score = int(grade.get("score", 0))
        except (ValueError, TypeError, AttributeError):
            score = 0
        if score > best_score:
            best_context, best_score = context, score
        if score >= RELEVANCE_THRESHOLD:
            return context, search_query
    return (best_context, rewritten) if best_score >= 3 else None


def agent_helper_stream(query: str, session_id: str | None = None):
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Question cannot be empty.")

    logger.info("Query received: %s", cleaned_query)
    answer_parts: list[str] = []
    history = _load_session_messages(session_id)

    try:
        kind, direct_answer = _classify_question(cleaned_query, history)
        logger.info("Question category: %s", kind)
        if kind == "other":
            answer_parts.append(direct_answer)
            yield direct_answer
            return

        if kind == "overview":
            full_text = fetch_all_policy_text()
            for chunk in chat_model.stream(
                [("system", OVERVIEW_SYSTEM_PROMPT), ("user", build_user_prompt(cleaned_query, full_text))]
            ):
                content = chunk.content
                if isinstance(content, str) and content:
                    answer_parts.append(content)
                    yield content
            return

        result = _retrieve_graded_context(cleaned_query, _previous_question(history))
        if result is None:
            answer_parts.append(UNKNOWN_ANSWER)
            yield UNKNOWN_ANSWER
            return
        context, search_query = result
        question_with_topic = f"{cleaned_query}\nSearch topic: {search_query}"
        for chunk in chat_model.stream(
            [("system", ANSWER_SYSTEM_PROMPT), ("user", build_user_prompt(question_with_topic, context))]
        ):
            content = chunk.content
            if isinstance(content, str) and content:
                answer_parts.append(content)
                yield content
    finally:
        answer = "".join(answer_parts).strip()
        if answer:
            _remember_exchange(session_id, cleaned_query, answer)
            logger.info("Answer ready (%s chars)", len(answer))


def agent_helper(query: str, session_id: str | None = None) -> str:
    answer = "".join(agent_helper_stream(query, session_id=session_id)).strip()
    return answer or UNKNOWN_ANSWER


async def main() -> int:
    logger.info("Running Axiom World policy assistant with model %s", OPENAI_CHAT_MODEL)
    print("Enter your query. Type 'exit' to quit.\n")

    while True:
        question = read_user_question()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            logger.info("Assistant stopped by user")
            break

        try:
            print(agent_helper(question))
        except Exception as exc:
            logger.error("Failed to answer query: %s", exc)
            logger.debug("Full error details", exc_info=True)

        print()

    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        logger.info("Assistant stopped by user")
        sys.exit(130)
    except Exception as exc:
        logger.error("Assistant failed: %s", exc)
        sys.exit(1)
