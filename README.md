# Policy RAG Assistant

Document-grounded policy Q&A with semantic chunking, retrieval grading and streamed answers. Built with Python, FastAPI, LangChain, OpenAI and Chroma; includes a browser UI and a fictional policy handbook for demonstrations.

## What it does

- Ingests Markdown policies into a persistent Chroma collection.
- Rewrites a question, retrieves relevant passages and grades the retrieved context before answering.
- Exposes JSON and server-sent-event chat endpoints with session identifiers.
- Preserves source metadata and labels the included handbook as fictional.

## Architecture

```mermaid
flowchart LR
  U[Browser chat UI] --> N[Nginx proxy]
  N --> A[FastAPI chat endpoints]
  A --> G[LangChain agent]
  G --> L[OpenAI chat model]
  G --> R[Rewrite search and grade tools]
  R --> C[(Chroma collection)]
  D[Markdown policy documents] --> I[Semantic ingestion pipeline]
  I --> E[OpenAI embeddings]
  I --> C
```

## Question workflow

```mermaid
flowchart TD
  Q[Question and session ID] --> W[Rewrite query]
  W --> S[Retrieve policy chunks]
  S --> V[Grade retrieved context]
  V --> O[Generate grounded response or fallback]
  O --> T[Return JSON or stream answer]
```

## Quick start

1. Install Docker with Compose support.
2. Create a local `.env` containing `OPENAI_API_KEY=your_key_here`.
3. Run `docker compose up -d --build`.
4. Open [the local chat UI](http://localhost:8080).

The first startup requires network access and paid provider credentials for embedding and chat. API credentials and runtime data are not published.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /chat` | Return an answer as JSON |
| `POST /chat/stream` | Stream tokens using SSE |
| `GET /docs` | FastAPI interactive API documentation |

Example request body: `{"message":"What leave policies are included?","session_id":"demo"}`.

## Repository map

| Path | Responsibility |
| --- | --- |
| `agent.py`, `tool.py`, `prompt.py` | Agent orchestration, tools and response instructions |
| `ingestion_pipeline.py` | Chunking, embeddings, collection readiness and ingestion |
| `api.py` | Chat API and streaming |
| `ui/` | Browser interface |
| `ingestion_docs/` | Fictional sample policies |
| `tests/` | Retrieval, ingestion and agent-flow checks |

## Validation and limitations

Run `python -m unittest discover -s tests -v` after installing dependencies. The tests use temporary Chroma collections and deterministic fake embeddings. Publishing the source is not evidence of a completed live provider test.

This is a portfolio implementation, not a hosted HR service. Answers can be incorrect; verify important decisions against the original policy. Session memory and logging require review before using real employee data. Authentication, rate limits and deployment hardening should be added for an internet-facing service.

## Detailed setup and operations

## Build and start

Create a local `.env` file containing `OPENAI_API_KEY=your_key_here`. Environment files are intentionally excluded from this repository.
Install Docker with Docker Compose support, then run:

```bash
docker compose up -d --build
```

Compose starts exactly three containers in this order:

1. `chroma_db` starts Chroma on port 8000, then runs `ingestion_pipeline.py` in
   the same container. Its health check passes only after ingestion succeeds.
2. `agent` starts on port 8006 after Chroma is healthy.
3. `ui` starts on port 8080 after the agent is healthy. Open
   http://localhost:8080 for the chat UI. The UI proxies chat requests to the
   agent over Compose's internal network.

There is no ingestion container. Ingestion runs once during Chroma startup;
restarts with the same completed build skip embedding calls. It does not run
inside Docker's image build because Chroma must be running before data can be
ingested. `docker compose build` alone does not start services or ingest data.

## Rebuilds and restarts

Documents are copied into the image, not mounted from the host. After changing
Markdown or application code, use `docker compose up -d --build` again. A changed
image has a new build marker and ingestion replaces its own policy collection.
A completely cached build reuses the marker and skips embeddings when the
existing collection is complete. `docker compose restart agent` does not ingest.
Restarting Chroma checks the collection and skips embedding calls if it is
already complete for that build.

Chroma persists records and completion metadata in the `chroma_data` named
volume. Normal `docker compose down` preserves it. Removing that volume removes
the database, so the next startup must ingest again. An interrupted ingestion
never marks the collection complete; a later run retries it. New embeddings are
prepared before collection replacement. Upload failure can leave the collection
unavailable until a successful retry; this is not a zero-downtime rebuild.
Do not run multiple Chroma instances against the same collection volume.

Useful commands:

```bash
docker compose logs -f chroma_db
docker compose logs -f agent
docker compose logs -f ui
docker compose ps -a
docker compose down
```

After fixing an ingestion error, run `docker compose up -d --build` again.
No Pinecone service, API key, or collection-listing agent tool is used. The agent
still uses rewrite, search, and grade tools, with the existing session memory and
streaming API.

## Semantic chunking

All document loading, embeddings, semantic chunking, collection setup, and
ingestion-state handling live in the single `ingestion_pipeline.py` file.
Importing it does not run ingestion; the agent reuses its embedding, connection,
and readiness helpers for search.

The chunker embeds neighboring sentence contexts and computes cosine distances
between them. Topic changes above the configured percentile become semantic
boundaries. Markdown headings also delimit policies and are carried into
continuation chunks. `SEMANTIC_MAX_CHARS` is a soft size cap: tables and list
blocks remain intact so benefits and approval rows keep their meaning.

Final chunks are embedded separately as passages and stored with source file,
title, position, and the document's opening blockquote notice. Retrieval returns
complete chunks with that notice so fictional policy details remain identified
as mock data. OpenAI uses the same embedding model for query and document text.

Ingestion and retrieval share `EMBEDDING_MODEL` and `EMBEDDING_DIMENSIONS`. The
pipeline rejects an existing collection that it does not own.
Change semantic settings in `.env` and run Compose again to regenerate chunks.
Provider usage includes semantic-context embeddings plus final-chunk embeddings.

## Local development

Python 3.12 is used in the Docker image. For local development:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start Chroma in one terminal:

```powershell
chroma run --host 127.0.0.1 --port 8000 --path ./chroma_data
```

In another terminal, with `.env` configured:

```powershell
python ingestion_pipeline.py
python -m uvicorn api:app --host 0.0.0.0 --port 8006
```

`python agent.py` provides the existing terminal chat after ingestion.
Chroma is exposed only on localhost port 8000 by Compose. A local `agent.py`
process can query the Chroma container through `CHROMA_HOST=localhost`. Runtime
readiness checks shared collection metadata and does not compare Docker and
local process build markers.

For policy questions, `agent.py` runs query rewriting, Chroma search, and
retrieval grading in that order before streaming an answer. Broad leave searches
also include the handbook's leave summary. This prevents an answer from being
returned before the retrieved chunks are graded.

## Verification

The tests use a real temporary Chroma collection and deterministic fake embeddings
without making model API calls:

```powershell
python -m unittest discover -s tests -v
```

The Compose configuration uses Docker's documented [dependency conditions](https://docs.docker.com/compose/how-tos/startup-order/).
The Chroma service uses the documented [client/server CLI](https://docs.trychroma.com/docs/run-chroma/client-server)
and [cosine collection configuration](https://docs.trychroma.com/docs/collections/configure).
