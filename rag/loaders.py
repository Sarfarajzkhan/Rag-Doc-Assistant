"""Load PDF, Markdown and text files into LangChain Documents with source metadata."""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED = {".pdf", ".md", ".txt"}


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        docs = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": path.name, "page": page_no}))
        return docs
    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        return [Document(page_content=text, metadata={"source": path.name, "page": None})] if text else []
    raise ValueError(f"Unsupported file type: {path.name} (supported: {', '.join(sorted(SUPPORTED))})")


def load_paths(paths: list[str | Path]) -> list[Document]:
    """Load files, expanding directories recursively."""
    docs: list[Document] = []
    for p in map(Path, paths):
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
        for f in files:
            docs.extend(load_file(f))
    return docs
