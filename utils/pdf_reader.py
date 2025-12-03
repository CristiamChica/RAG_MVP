import pdfplumber
import re
from pathlib import Path

def load_pdf(path: str) -> str:
    """ Load a PDF from a given path and return the raw extracted text."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {path}")

    full_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text)
    
    return "\n".join(full_text)


def clean_text(text: str) -> str:
    """Clean raw PDF text: remove multiple spaces, page numbers, 
    hyphen breaks, and normalize whitespace."""
    
    # Remove "page X" patterns
    text = re.sub(r"\bPage\s*\d+\b", "", text, flags=re.IGNORECASE)
    # Remove page numbers appearing alone on a line
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    # Fix "eco-\nnomy" → "economy"
    text = re.sub(r"-\n", "", text)
    # Replace newlines with spaces where appropriate
    text = re.sub(r"\n+", " ", text)
    # Remove multiple spaces
    text = re.sub(r"\s{2,}", " ", text)
    # Strip leading/trailing whitespace
    text = text.strip()

    return text
