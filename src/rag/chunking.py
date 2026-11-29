"""Header-aware Markdown and recursive text chunking with code-fence preservation."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag.models import DocumentChunk, DocumentInput

_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_CODE_FENCE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)


def slugify(text: str) -> str:
    """Convert arbitrary text into a stable lowercase identifier."""
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug or "document"


def compute_content_hash(doc: DocumentInput) -> str:
    """Return a stable SHA-256 hash over document title, category, and content."""
    payload = f"{doc.title}\n{doc.category}\n{doc.content}".encode()
    return hashlib.sha256(payload).hexdigest()


def _split_by_headers(text: str) -> list[tuple[str, str]]:
    """Split markdown text into (section_breadcrumb, body) tuples outside code fences."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    headers: dict[int, str] = {}
    current_lines: list[str] = []
    in_fence = False

    def current_breadcrumb() -> str:
        parts = [headers[level] for level in sorted(headers) if headers[level]]
        return " > ".join(parts)

    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        match = None if in_fence else _HEADER_RE.match(line)
        if match:
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_breadcrumb(), body))
                current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            headers[level] = title
            for deeper in list(headers):
                if deeper > level:
                    del headers[deeper]
        else:
            current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_breadcrumb(), body))

    if not sections and text.strip():
        sections.append(("", text.strip()))

    return sections


def _recursive_split_prose(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursively split prose along semantic boundaries with bounded overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", "; ", ", ", " "]
    chosen_parts: list[str] | None = None
    joiner = " "

    for sep in separators:
        if sep in text:
            parts = [p.strip() for p in text.split(sep) if p.strip()]
            if len(parts) > 1:
                chosen_parts = parts
                joiner = sep
                break

    if chosen_parts is None:
        step = max(1, chunk_size - chunk_overlap)
        return [text[i : i + chunk_size] for i in range(0, len(text), step)]

    chunks: list[str] = []
    current = ""

    for part in chosen_parts:
        if len(part) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_recursive_split_prose(part, chunk_size, chunk_overlap))
            continue

        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if chunk_overlap > 0 and current:
                tail = current[-chunk_overlap:].lstrip()
                overlap_candidate = f"{tail}{joiner}{part}" if tail else part
                current = overlap_candidate if len(overlap_candidate) <= chunk_size else part
            else:
                current = part

    if current:
        chunks.append(current)

    return chunks


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text while preserving intact fenced code blocks when reasonably sized."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    segments = _CODE_FENCE_RE.split(text)
    if len(segments) == 1:
        return _recursive_split_prose(text, chunk_size, chunk_overlap)

    chunks: list[str] = []
    buffer = ""
    for seg in segments:
        seg_clean = seg.strip()
        if not seg_clean:
            continue
        is_fence = seg_clean.startswith("```") and seg_clean.endswith("```")
        if is_fence and len(seg_clean) <= int(chunk_size * 1.4):
            candidate = f"{buffer}\n\n{seg_clean}" if buffer else seg_clean
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    chunks.extend(_recursive_split_prose(buffer, chunk_size, chunk_overlap))
                    buffer = ""
                chunks.append(seg_clean)
        else:
            if buffer:
                combined = f"{buffer}\n\n{seg_clean}"
                chunks.extend(_recursive_split_prose(combined, chunk_size, chunk_overlap))
                buffer = ""
            else:
                chunks.extend(_recursive_split_prose(seg_clean, chunk_size, chunk_overlap))

    if buffer:
        chunks.extend(_recursive_split_prose(buffer, chunk_size, chunk_overlap))

    return chunks


def chunk_document(
    doc: DocumentInput,
    chunk_size: int = 650,
    chunk_overlap: int = 90,
) -> list[DocumentChunk]:
    """Split a DocumentInput into header-preserving DocumentChunks."""
    doc_id = doc.doc_id or slugify(doc.title)
    content_hash = compute_content_hash(doc)
    ingested_at = datetime.now(UTC).isoformat()
    sections = _split_by_headers(doc.content)
    chunks: list[DocumentChunk] = []
    idx = 0

    for section, body in sections:
        sub_texts = _recursive_split(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for text in sub_texts:
            meta: dict[str, Any] = {
                **doc.metadata,
                "doc_id": doc_id,
                "title": doc.title,
                "section": section,
                "source": doc.source,
                "category": doc.category,
                "chunk_index": idx,
                "content_sha256": content_hash,
                "ingested_at": ingested_at,
            }
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::chunk_{idx:03d}",
                    doc_id=doc_id,
                    title=doc.title,
                    section=section,
                    content=text,
                    chunk_index=idx,
                    metadata=meta,
                )
            )
            idx += 1

    return chunks


def _parse_markdown_file(path: Path) -> DocumentInput:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    title = path.stem.replace("-", " ").replace("_", " ").title()
    category = "general"
    metadata: dict[str, Any] = {"filename": path.name}
    body_start = 0

    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                body_start = i + 1
                break
            if ":" in lines[i]:
                key, val = lines[i].split(":", 1)
                k = key.strip().lower()
                v = val.strip().strip('"').strip("'")
                if k == "title" and v:
                    title = v
                elif k == "category" and v:
                    category = v
                elif k == "doc_id" and v:
                    metadata["explicit_doc_id"] = v
                elif v:
                    metadata[k] = v
    else:
        for line in lines:
            if line.startswith("# "):
                title = line[2:].strip()
                break

    content = "\n".join(lines[body_start:]).strip()
    doc_id = str(metadata.pop("explicit_doc_id", path.stem))
    return DocumentInput(
        doc_id=doc_id,
        title=title,
        content=content,
        source=f"corpus/{path.name}",
        category=category,
        metadata=metadata,
    )


def load_markdown_corpus(corpus_dir: Path) -> list[DocumentInput]:
    """Load markdown files from a directory into DocumentInput objects."""
    return [_parse_markdown_file(path) for path in sorted(corpus_dir.glob("*.md"))]


def load_corpus_directory(corpus_dir: Path) -> list[DocumentInput]:
    """Load .md, .txt, and .json document files from a directory."""
    docs: list[DocumentInput] = []
    for path in sorted(corpus_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".md":
            docs.append(_parse_markdown_file(path))
        elif suffix == ".txt":
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append(
                    DocumentInput(
                        doc_id=path.stem,
                        title=path.stem.replace("-", " ").replace("_", " ").title(),
                        content=text,
                        source=f"corpus/{path.name}",
                        category="general",
                    )
                )
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            items = payload if isinstance(payload, list) else [payload]
            for item in items:
                docs.append(DocumentInput.model_validate(item))
    return docs
