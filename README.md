# RAG Resume QA

This repo contains a simplified Retrieval-Augmented Generation (RAG) script that answers
questions from a local PDF using FAISS + Groq.

## Setup

1) Create and activate a virtual environment:

```bash
python -m venv env
source env/bin/activate
```

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Create a `.env` file with your Groq API key:

```bash
GROQ_API_KEY=your_groq_key_here
```

## Run

Index the default PDF and ask a question:

```bash
python rag.py --query "Does Jeff Sirocki have experience with Agentic RAG?"

#If it misses, try bumping retrieval:
python rag.py --rebuild --query "Does Jeff Sirocki have experience with RAG?" --top-k 10
```

Optional flags:

```bash
python rag.py --pdf jeffsirocki_resume_rag.pdf --query "Your question" --top-k 5
python rag.py --rebuild --query "Rebuild the index and ask"
```

## Notes

- The FAISS index is stored in `tmp/faiss_index`.
- Use `--rebuild` if you change the PDF or want to refresh embeddings.
- RAG queries get keyword expansion to improve retrieval for related terms.
