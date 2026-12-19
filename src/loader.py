import logging
from pathlib import Path

from pypdf import PdfReader

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_txt(path):
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_pdf(path):
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_document(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        text = load_pdf(path)
    elif ext in {".txt", ".md"}:
        text = load_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return {"source": path.name, "text": text}


def load_directory(directory=DATA_DIR):
    directory = Path(directory)
    if not directory.exists():
        logger.warning("Directory %s does not exist", directory)
        return []
    docs = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            doc = load_document(path)
        except Exception as exc:
            logger.warning("Skipping %s: %s", path.name, exc)
            continue
        if not doc["text"].strip():
            logger.warning("Skipping %s: no extractable text (scanned PDF?)", path.name)
            continue
        docs.append(doc)
    return docs