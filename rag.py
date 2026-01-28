import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

DEFAULT_PDF = "jeffsirocki_resume_rag.pdf"
DEFAULT_INDEX_DIR = "tmp/faiss_index"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def build_vector_store(pdf_path: Path, embeddings: HuggingFaceEmbeddings, index_dir: Path) -> FAISS:
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    vector_db = FAISS.from_documents(chunks, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vector_db.save_local(str(index_dir))
    return vector_db


def load_vector_store(index_dir: Path, embeddings: HuggingFaceEmbeddings) -> FAISS:
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def answer_query(vector_db: FAISS, llm: ChatGroq, query: str, top_k: int) -> str:
    docs = vector_db.similarity_search(query, k=top_k)
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = (
        "You are a helpful assistant. Use the context to answer the question. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:"
    )
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple PDF RAG over a local document.")
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="Path to the PDF to index.")
    parser.add_argument("--query", required=True, help="Question to answer.")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="FAISS index directory.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the FAISS index.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Groq model name.")
    return parser.parse_args()


def main() -> None:
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is required. Set it in .env or the environment.")

    args = parse_args()
    pdf_path = Path(args.pdf)
    index_dir = Path(args.index_dir)

    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if args.rebuild or not index_dir.exists():
        vector_db = build_vector_store(pdf_path, embeddings, index_dir)
    else:
        vector_db = load_vector_store(index_dir, embeddings)

    llm = ChatGroq(
        model=args.model,
        temperature=0,
        max_tokens=500,
        timeout=None,
        max_retries=2,
    )

    answer = answer_query(vector_db, llm, args.query, args.top_k)
    print(answer)


if __name__ == "__main__":
    main()
