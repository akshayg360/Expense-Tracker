import re

import pdfplumber

_PATTERNS = [
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[CARD]"),
    (re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b"), "[AADHAAR]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    (re.compile(r"\b\d{11,18}\b"), "[ACCOUNT_NUMBER]"),
    (re.compile(r"(?i)(?:cust(?:omer)?\s*id|cif(?:\s*no)?|customer\s*number)[:\s]+\S+"), "[CUSTOMER_ID]"),
]


def extract_pages(pdf_path: str, password: str | None = None) -> list[str]:
    """Return raw text per page (one string per page)."""
    pages: list[str] = []
    with pdfplumber.open(pdf_path, password=password) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return pages


def extract_text(pdf_path: str, password: str | None = None) -> str:
    return "\n".join(extract_pages(pdf_path, password))


def sanitize(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def extract_and_sanitize(pdf_path: str, password: str | None = None) -> str:
    return sanitize(extract_text(pdf_path, password))


def extract_sanitized_pages(pdf_path: str, password: str | None = None) -> list[str]:
    """Per-page text with PII masking applied to each page."""
    return [sanitize(p) for p in extract_pages(pdf_path, password)]
