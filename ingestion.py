
import re

import pymupdf

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _norm_cell(text):
    return re.sub(r"\s+", " ", str(text)).strip() if text else ""


def _render_table(page, table):
    """Render a detected table as compact pipe-delimited rows.

    Each cell's text is extracted with ``clip=`` on its own bounding
    box so that words keep their original spacing (unlike
    ``table.extract()``, which merges glyphs without spaces).
    """
    lines = []
    try:
        rows = table.rows
    except Exception:
        rows = []

    for row in rows:
        cells = []
        for cell in getattr(row, "cells", []) or []:
            if cell is None:
                continue
            try:
                text = page.get_text(
                    "text", clip=pymupdf.Rect(cell)
                )
            except Exception:
                text = ""
            norm = _norm_cell(text)
            if norm:
                cells.append(norm)
        if cells:
            lines.append(" | ".join(cells))

    if not lines:
        for row in table.extract():
            cells = [
                cell for cell in (_norm_cell(c) for c in row) if cell
            ]
            if cells:
                lines.append(" | ".join(cells))

    return "\n".join(lines)


def _usable_table(table):
    try:
        return table.row_count >= 2 and table.col_count >= 2
    except Exception:
        return False


def _page_content(page):
    """Extract page text with tables rendered as structured rows.

    Detected tables replace the raw text blocks inside their bounding
    box with a pipe-delimited rendering, preserving reading order and
    keeping headers attached to their rows. Falls back to plain text
    extraction whenever table detection fails or finds nothing.
    """
    try:
        tables = [
            t for t in page.find_tables().tables if _usable_table(t)
        ]
    except Exception:
        tables = []

    if not tables:
        return page.get_text("text").strip()

    try:
        rects = [pymupdf.Rect(t.bbox) for t in tables]
        blocks = page.get_text("blocks")
    except Exception:
        return page.get_text("text").strip()

    parts = []
    emitted = set()

    for block in sorted(blocks, key=lambda b: (b[1], b[0])):
        x0, y0, x1, y1, text, _block_no, block_type = block
        if block_type != 0 or not text or not text.strip():
            continue

        center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        table_index = next(
            (i for i, rect in enumerate(rects) if rect.contains(center)),
            None,
        )

        if table_index is not None:
            if table_index not in emitted:
                rendered = _render_table(page, tables[table_index])
                if rendered:
                    parts.append(rendered)
                emitted.add(table_index)
            continue

        parts.append(text.strip())

    for index, table in enumerate(tables):
        if index not in emitted:
            rendered = _render_table(page, table)
            if rendered:
                parts.append(rendered)

    return "\n".join(parts).strip()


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

                    text = _page_content(page).strip()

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
