from pathlib import Path
import requests


OUTPUT_DIR = Path("data/books")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


BOOKS = {
    "whitehouse_cookbook.txt": "https://www.gutenberg.org/cache/epub/13923/pg13923.txt",
    "belgian_cookbook.txt": "https://www.gutenberg.org/cache/epub/7223/pg7223.txt",
    "cookbook_tested_recipes.txt": "https://www.gutenberg.org/cache/epub/68983/pg68983.txt",
}


def download_book(filename: str, url: str) -> None:
    print(f"Downloading {filename}...")

    headers = {
        "User-Agent": "LangGraph-FAISS-Recipe-Agent/1.0"
    }

    response = requests.get(url, headers=headers, timeout=60)
    response.raise_for_status()

    text = response.text

    output_path = OUTPUT_DIR / filename
    output_path.write_text(text, encoding="utf-8")

    print(f"Saved: {output_path}")


def main():
    for filename, url in BOOKS.items():
        download_book(filename, url)

    print("\nDone. Cookbooks saved in data/books/")


if __name__ == "__main__":
    main()