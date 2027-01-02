"""Document parser without AI models (``SMARTRAG_DOCUMENT_PARSER=light``).

Reads the text layer of PDFs page by page; scanned pages have none. Tables,
web pages, e-books, e-mails and pictures go through the format converters.
"""
from __future__ import annotations

from pathlib import Path

from app.services.document_parser.docling_parser import DoclingDocumentParser
from app.services.models.parsed_document import EnrichedChunk, ParsedDocument


class LightDocumentParser(DoclingDocumentParser):
    parser_name = "light"

    @staticmethod
    def supported_extensions() -> set[str]:
        from app.services.format_converters import CONVERTIBLE_EXTENSIONS

        return {".pdf", ".txt", ".md"} | CONVERTIBLE_EXTENSIONS

    def parse(self, file_path: str | Path, document_id: int, original_filename: str) -> ParsedDocument:
        path = Path(file_path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(path, document_id, original_filename)
        if suffix in (".txt", ".md"):
            return self._parse_legacy(path, document_id, original_filename)
        if suffix in self.supported_extensions():
            return self._parse_converted(path, document_id, original_filename)
        raise ValueError(f"{suffix} files need the full version of smart-rag. Save it as PDF and try again.")

    def _parse_pdf(self, path: Path, document_id: int, name: str) -> ParsedDocument:
        from pypdf import PdfReader

        from app.services.chunker import DocumentChunker

        pages = [(p.extract_text() or "").strip() for p in PdfReader(str(path)).pages]
        if not any(pages):
            raise ValueError("This PDF has no text, only pictures of pages. The full version of smart-rag can read it.")
        chunker = DocumentChunker(chunk_size=1000, chunk_overlap=100)
        chunks = [
            EnrichedChunk(content=t.content, chunk_index=0, source_file=name, document_id=document_id, page_no=n)
            for n, text in enumerate(pages, 1) if text
            for t in chunker.split_text(text=text, source=name)
        ]
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
        return ParsedDocument(document_id=document_id, original_filename=name, markdown="\n\n---\n\n".join(pages),
                              page_count=len(pages), chunks=chunks, images=[], tables_count=0)
