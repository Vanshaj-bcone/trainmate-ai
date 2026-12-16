"""Extract text, tables and (optionally) image content from PDF, DOCX and TXT files.

Tables are converted to Markdown so rows and columns stay intact. Content is kept
in reading order so tables and images stay next to the text that describes them.
"""

import io
import re
from pathlib import Path

import docx
import pymupdf
from docx.table import Table
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def validate_file(filename: str) -> str:
    """Return the lowercase extension, or raise ValueError if unsupported."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'none'}'. Please upload a PDF, DOCX or TXT file."
        )
    return ext


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _image_block(text: str) -> str:
    return f"[Image content]\n{text}" if text else ""


def _rows_to_markdown(rows: list[list]) -> str:
    """Render table rows (first row = header) as Markdown, dropping empty rows/columns."""
    rows = [[(c or "").strip().replace("\n", " ").replace("|", "\\|") for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]
    rows = [[r[j] for j in keep] for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(keep)]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


# ---------- PDF ----------

def _read_pdf_image(pdf, xref: int) -> bytes | None:
    try:
        pix = pymupdf.Pixmap(pdf, xref)
        if pix.n - pix.alpha >= 4:  # CMYK -> RGB
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        return pix.tobytes("png")
    except Exception:
        return None


def _load_pdf(data: bytes, filename: str, image_reader) -> list[Document]:
    docs = []
    seen_images: set[int] = set()  # skip logos repeated on every page
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for i, page in enumerate(pdf):
            items: list[tuple[float, str]] = []  # (vertical position, text)

            tables = page.find_tables().tables
            table_rects = [pymupdf.Rect(t.bbox) for t in tables]
            for t in tables:
                items.append((t.bbox[1], _rows_to_markdown(t.extract())))

            for x0, y0, x1, y1, text, _, block_type in page.get_text("blocks"):
                if block_type != 0:
                    continue
                center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
                if any(center in r for r in table_rects):  # already captured as a table
                    continue
                items.append((y0, text))

            if image_reader is not None:
                if not any(t.strip() for _, t in items):
                    # Scanned / image-only page: read the whole rendered page.
                    png = page.get_pixmap(dpi=150).tobytes("png")
                    items.append((0, _image_block(image_reader.read(png))))
                else:
                    for img in page.get_images(full=True):
                        xref = img[0]
                        if xref in seen_images:
                            continue
                        seen_images.add(xref)
                        png = _read_pdf_image(pdf, xref)
                        if png is None:
                            continue
                        rects = page.get_image_rects(xref)
                        y = rects[0].y0 if rects else page.rect.height
                        items.append((y, _image_block(image_reader.read(png))))

            items.sort(key=lambda it: it[0])
            text = _clean("\n\n".join(t for _, t in items if t.strip()))
            if text:
                docs.append(Document(page_content=text, metadata={"source": filename, "page": i + 1}))
    return docs


# ---------- DOCX ----------

def _docx_table_to_markdown(table: Table) -> str:
    return _rows_to_markdown([[cell.text for cell in row.cells] for row in table.rows])


def _load_docx(data: bytes, filename: str, image_reader) -> list[Document]:
    d = docx.Document(io.BytesIO(data))
    parts: list[str] = []
    for block in d.iter_inner_content():  # paragraphs and tables in document order
        if isinstance(block, Table):
            parts.append(_docx_table_to_markdown(block))
            continue
        style = block.style.name if block.style is not None else ""
        text = block.text.strip()
        if text:
            parts.append(f"## {text}" if style.startswith("Heading") else text)
        if image_reader is not None:
            for rel_id in block._p.xpath(".//a:blip/@r:embed"):
                part = d.part.related_parts.get(rel_id)
                if part is not None:
                    parts.append(_image_block(image_reader.read(part.blob)))
    text = _clean("\n\n".join(p for p in parts if p))
    return [Document(page_content=text, metadata={"source": filename})] if text else []


# ---------- TXT ----------

def _load_txt(data: bytes, filename: str, image_reader) -> list[Document]:
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1")
    text = _clean(raw)
    return [Document(page_content=text, metadata={"source": filename})] if text else []


def load_document(data: bytes, filename: str, image_reader=None) -> list[Document]:
    """Extract content as LangChain Documents. PDFs yield one Document per page.

    Pass an ImageReader (modules.image_reader) to also extract text/tables from images.
    """
    ext = validate_file(filename)
    loader = {".pdf": _load_pdf, ".docx": _load_docx, ".txt": _load_txt}[ext]
    docs = loader(data, filename, image_reader)
    if not docs:
        hint = (
            "Enable image reading in .env to process scanned documents."
            if image_reader is None
            else "The document appears to be empty."
        )
        raise ValueError(f"No text could be extracted from this document. {hint}")
    return docs
