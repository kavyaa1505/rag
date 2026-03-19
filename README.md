# Advanced Gemini RAG Chatbot

This project is a Streamlit-based research assistant that ingests PDFs/images, builds a FAISS vector index, stores conversation state in Redis, and answers questions with Gemini.

## Features
- Upload one or more PDFs/images.
- Automatic document preparation on upload (no manual prepare button).
- OCR for images via `pytesseract`.
- FAISS retrieval with sentence-transformer embeddings.
- Redis-backed chat history and response caching.
- Multi-turn Q&A with conversation continuity.

## Project Layout
- `app/main.py`: Streamlit UI and orchestration.
- `src/document_loader.py`: PDF/image text extraction and cleaning.
- `src/vector_store.py`: FAISS index build/search utilities.
- `src/cache.py`: Redis cache/history manager.
- `src/gemini_client.py`: Gemini client and prompting logic.
- `Dockerfile`: App container build.
- `docker-compose.yml`: App + Redis stack.

## Local Run
1. Create and activate virtual environment.
2. Install dependencies.
3. Set `.env` from `.env.example` and add `GOOGLE_API_KEY`.
   Optional model overrides:
   - `GEMINI_TEXT_MODEL` (default `gemini-2.5-flash`)
   - `GEMINI_VISION_MODEL` (default `gemini-2.5-pro`)
4. Start Redis.
5. Run Streamlit.

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
streamlit run app/main.py
```

## Containerization

### Recommended: Docker Compose (App + Redis)
1. Ensure `.env` exists and contains `GOOGLE_API_KEY`.
2. Start the stack:

```bash
docker compose up --build
```

3. Open: `http://localhost:8501`
4. Stop:

```bash
docker compose down
```

### Standalone App Container
Use this only if you already have Redis running externally.

```bash
docker build -t gemini-rag-chatbot .
docker run --env-file .env -e REDIS_URL=redis://host.docker.internal:6379/0 -p 8501:8501 gemini-rag-chatbot
```

## Notes
- The Docker image installs `tesseract-ocr` for image text extraction.
- `.env` is ignored by git and should never be committed.
- FAISS index files persist in Docker named volumes (`app_data`, `app_state`) to avoid host path conflicts.
