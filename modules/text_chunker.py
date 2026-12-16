"""Split extracted text into overlapping, token-sized chunks.

Markdown tables are kept whole when they fit in a chunk. Larger tables are split
by rows, and each part repeats the header row so values keep their column names.
"""

import re

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 150
MAX_TABLE_PART_TOKENS = 700  # leave room for the overlap / surrounding text

_enc = tiktoken.get_encoding("cl100k_base")
_TABLE_RE = re.compile(r"(?:^\|.*\|[ \t]*\n?)+", re.MULTILINE)
_SEPARATOR_ROW_RE = re.compile(r"^\|[\s:|-]+\|$")

_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=CHUNK_SIZE_TOKENS,
    chunk_overlap=CHUNK_OVERLAP_TOKENS,
)


def _tokens(text: str) -> int:
    return len(_enc.encode(text))


def _split_table(table: str) -> str:
    """Return the table as one block, or several header-repeating blocks if too large."""
    if _tokens(table) <= MAX_TABLE_PART_TOKENS:
        return table
    lines = table.split("\n")
    header_len = 2 if len(lines) > 1 and _SEPARATOR_ROW_RE.match(lines[1]) else 1
    header, body = lines[:header_len], lines[header_len:]
    header_tokens = _tokens("\n".join(header))

    parts, current, current_tokens = [], [], header_tokens
    for line in body:
        line_tokens = _tokens(line) + 1
        if current and current_tokens + line_tokens > MAX_TABLE_PART_TOKENS:
            parts.append("\n".join(header + current))
            current, current_tokens = [], header_tokens
        current.append(line)
        current_tokens += line_tokens
    if current:
        parts.append("\n".join(header + current))
    return "\n\n".join(parts)


def _prepare_tables(text: str) -> str:
    """Isolate each table with blank lines so the splitter treats it as one unit."""
    return _TABLE_RE.sub(lambda m: "\n\n" + _split_table(m.group(0).strip()) + "\n\n", text)


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into chunks; each chunk keeps its source/page metadata."""
    prepared = [
        Document(page_content=_prepare_tables(d.page_content), metadata=dict(d.metadata))
        for d in docs
    ]
    chunks = _splitter.split_documents(prepared)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    return chunks
