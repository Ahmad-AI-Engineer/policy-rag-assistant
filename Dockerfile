FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cached with the source snapshot; changed images get a new ingestion marker.
RUN python -c "from pathlib import Path; from uuid import uuid4; Path('/app/.build-id').write_text(str(uuid4()))"

EXPOSE 8006

CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8006"]
