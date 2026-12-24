from __future__ import annotations

import json
import os
from queue import Empty, Queue
from threading import Thread

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent import agent_helper, agent_helper_stream, logger
from prompt import FALLBACK_ERROR_RESPONSE


CORS_ORIGINS = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()]
SSE_KEEPALIVE_SECONDS = int(os.getenv("SSE_KEEPALIVE_SECONDS", "10"))
EMPTY_STREAM_ERROR = "The assistant did not return a response. Please try again."


class MessageRequest(BaseModel):
    message: str
    session_id: str | None = None


class AnswerResponse(BaseModel):
    answer: str


app = FastAPI(title="Policy RAG Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat", response_model=AnswerResponse)
def chat(req: MessageRequest) -> AnswerResponse:
    logger.info("Payload received on /chat: message=%r, session_id=%r", req.message, req.session_id)
    try:
        return AnswerResponse(answer=agent_helper(req.message, session_id=req.session_id))
    except Exception:
        logger.exception("Agent failed for query: %r", req.message)
        return AnswerResponse(answer=FALLBACK_ERROR_RESPONSE)


@app.post("/chat/stream")
def chat_stream(req: MessageRequest):
    logger.info("Payload received on /chat/stream: message=%r, session_id=%r", req.message, req.session_id)

    def event_stream():
        queue: Queue[tuple[str, str]] = Queue()

        def produce():
            try:
                for token in agent_helper_stream(req.message, session_id=req.session_id):
                    queue.put(("token", token))
            except Exception as exc:
                logger.error("Agent failed for query: %r: %s", req.message, exc, exc_info=True)
                queue.put(("error", str(exc)))
            finally:
                queue.put(("done", ""))

        Thread(target=produce, name="chat-stream", daemon=True).start()

        token_count = 0
        failed = False
        while True:
            try:
                kind, payload = queue.get(timeout=SSE_KEEPALIVE_SECONDS)
            except Empty:
                yield ": keepalive\n\n"
                continue

            if kind == "token":
                token_count += 1
                yield f"data: {json.dumps({'token': payload})}\n\n"
            elif kind == "error":
                failed = True
                yield f"data: {json.dumps({'error': payload})}\n\n"
            else:
                if not token_count and not failed:
                    logger.warning("Agent produced no tokens for query: %r", req.message)
                    yield f"data: {json.dumps({'error': EMPTY_STREAM_ERROR})}\n\n"
                yield "data: [DONE]\n\n"
                return

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
