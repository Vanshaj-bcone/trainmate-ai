"""Read text and tables from images using an OpenAI vision model."""

import base64
import os

import pymupdf
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

MIN_IMAGE_SIDE_PX = 80  # smaller images are icons/bullets, not content

PROMPT = """This image comes from an internal training document. Extract its information as text:
- Transcribe all readable text exactly.
- Render any table as a Markdown table, keeping every row and column.
- For a chart or diagram, briefly describe the information it conveys (values, steps, relationships).
- If the image holds no useful information (logo, decorative photo, blank), reply with exactly: NONE"""


def _to_png(data: bytes) -> bytes | None:
    """Convert any image PyMuPDF can decode to PNG; None if unreadable or too small."""
    try:
        pix = pymupdf.Pixmap(data)
        if pix.width < MIN_IMAGE_SIDE_PX or pix.height < MIN_IMAGE_SIDE_PX:
            return None
        if pix.alpha or pix.n - pix.alpha >= 4:  # drop alpha / convert CMYK
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix, 0)
        return pix.tobytes("png")
    except Exception:
        return None


class ImageReader:
    """Calls the vision model per image, up to a per-document limit."""

    def __init__(self, model: str, max_images: int):
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.max_images = max_images
        self.count = 0

    def read(self, data: bytes) -> str:
        if self.count >= self.max_images:
            return ""
        png = _to_png(data)
        if png is None:
            return ""
        self.count += 1
        b64 = base64.b64encode(png).decode()
        msg = HumanMessage(
            content=[
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        )
        text = self.llm.invoke([msg]).content.strip()
        return "" if text.upper() == "NONE" else text


def get_image_reader() -> ImageReader | None:
    """Return a reader, or None when image reading is disabled in .env."""
    from modules.llm_service import get_provider

    if get_provider() != "openai":  # vision model needs OpenAI
        return None
    if os.getenv("ENABLE_IMAGE_READING", "true").lower() not in ("1", "true", "yes"):
        return None
    return ImageReader(
        model=os.getenv("VISION_MODEL", "gpt-4o-mini"),
        max_images=int(os.getenv("MAX_IMAGES_PER_DOCUMENT", "30")),
    )
