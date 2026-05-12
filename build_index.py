from pathlib import Path
import re

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


BOOKS_DIR = Path("data/books")
INDEX_PATH = "faiss_index"

EMBED_MODEL = "nomic-embed-text"


def remove_gutenberg_boilerplate(text: str) -> str:
    """
    Removes common Project Gutenberg header/footer text.
    This does not need to be perfect for Version 1.
    """
    start_markers = [
        "*** START OF THE PROJECT GUTENBERG EBOOK",
        "*** START OF THIS PROJECT GUTENBERG EBOOK",
    ]

    end_markers = [
        "*** END OF THE PROJECT GUTENBERG EBOOK",
        "*** END OF THIS PROJECT GUTENBERG EBOOK",
    ]

    upper_text = text.upper()

    start_index = 0
    for marker in start_markers:
        idx = upper_text.find(marker)
        if idx != -1:
            line_end = text.find("\n", idx)
            start_index = line_end + 1
            break

    end_index = len(text)
    for marker in end_markers:
        idx = upper_text.find(marker)
        if idx != -1:
            end_index = idx
            break

    return text[start_index:end_index]


def clean_text(text: str) -> str:
    text = remove_gutenberg_boilerplate(text)
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def split_into_chunks(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[str]:
    """
    Simple chunking for Version 1.

    We are not extracting perfect recipe objects yet.
    We are creating searchable cookbook passages.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if len(chunk) >= 300:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def load_cookbook_chunks() -> list[str]:
    book_paths = sorted(BOOKS_DIR.glob("*.txt"))

    if not book_paths:
        raise FileNotFoundError(
            "No cookbook files found. Run: python scripts/download_books.py"
        )

    all_chunks = []

    for path in book_paths:
        print(f"Reading {path.name}...")

        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_text(raw_text)
        chunks = split_into_chunks(cleaned)

        print(f"  Created {len(chunks)} chunks.")

        for i, chunk in enumerate(chunks):
            chunk_with_source = (
                f"Source book: {path.name}\n"
                f"Chunk number: {i}\n\n"
                f"{chunk}"
            )
            all_chunks.append(chunk_with_source)

    return all_chunks


def main():
    print("Loading cookbook chunks...")
    chunks = load_cookbook_chunks()

    print(f"\nTotal chunks: {len(chunks)}")

    print("Creating embeddings with Ollama...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    print("Building FAISS index...")
    db = FAISS.from_texts(texts=chunks, embedding=embeddings)

    print("Saving FAISS index...")
    db.save_local(INDEX_PATH)

    print("\nDone. Cookbook FAISS index saved to faiss_index/")


if __name__ == "__main__":
    main()