
import pymupdf

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _read_text_file(file_path):
    """Read a text file, falling back to lossy UTF-8 decoding."""
    try:
        return file_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        return file_path.read_text(
            encoding="utf-8", errors="replace"
        ).strip()


# Extract a single PDF or TXT file with per-file status.
#
# Returns a dict:
#   name            - file name
#   status          - "ok" | "empty" | "no_text" | "unsupported" | "error"
#   documents       - list of langchain Document objects
#   pages_total     - number of pages (1 for txt, 0 for unreadable)
#   pages_extracted - pages that produced text
#   skipped_pages   - 1-based page numbers with no extractable text
#   error           - exception for status "error"/"unsupported", else None
def extract_file(file_path):
    file_path = Path(file_path)

    result = {
        "name": file_path.name,
        "status": "ok",
        "documents": [],
        "pages_total": 0,
        "pages_extracted": 0,
        "skipped_pages": [],
        "error": None,
    }

    suffix = file_path.suffix.lower()

    if suffix not in (".pdf", ".txt"):
        result["status"] = "unsupported"
        result["error"] = ValueError("Unsupported file format")
        return result

    try:
        if suffix == ".pdf":

            with pymupdf.open(file_path) as pdf:

                result["pages_total"] = pdf.page_count

                for page_number, page in enumerate(pdf):

                    text = page.get_text("text").strip()

                    if not text:
                        result["skipped_pages"].append(page_number + 1)
                        continue

                    result["documents"].append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file_path.name,
                                "page": page_number + 1
                            }
                        )
                    )
                    result["pages_extracted"] += 1

        else:

            result["pages_total"] = 1
            text = _read_text_file(file_path)

            if text:
                result["documents"].append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_path.name,
                            "page": 1
                        }
                    )
                )
                result["pages_extracted"] = 1

    except Exception as exc:
        result["status"] = "error"
        result["error"] = exc
        result["documents"] = []
        result["pages_extracted"] = 0
        return result

    if result["pages_extracted"] == 0:
        if suffix == ".pdf" and result["pages_total"] > 0:
            result["status"] = "no_text"
        else:
            result["status"] = "empty"

    return result


# Load one PDF or TXT file
def load_document(file_path):
    result = extract_file(file_path)

    if result["status"] == "unsupported":
        raise result["error"]

    if result["status"] == "error":
        raise result["error"]

    return result["documents"]


# Load all supported files from a folder
def load_documents(folder_path):

    folder_path = Path(folder_path)

    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    documents = []

    for file_path in sorted(folder_path.iterdir()):

        if file_path.suffix.lower() in [".pdf", ".txt"]:
            documents.extend(load_document(file_path))

    if not documents:
        raise ValueError("No readable text found in the documents folder")

    return documents


# Split documents into smaller chunks
def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    return text_splitter.split_documents(documents)


# Test ingestion
if __name__ == "__main__":

    documents = load_documents("documents")
    chunks = split_documents(documents)

    print("\nTotal pages/documents:", len(documents))
    print("Total chunks:", len(chunks))

    for doc in documents:
        print(
            doc.metadata,
            "| Characters:",
            len(doc.page_content)
        )
