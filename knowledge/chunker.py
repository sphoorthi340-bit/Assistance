"""
Document Chunker for Knowledge Pipeline (REV 8)
Implements metadata-rich chunking preserving section titles, headings, and page refs.
"""
import re
from typing import List, Dict, Any
from dataclasses import dataclass
from backend.logger import get_logger
from configs.settings import get_settings

logger = get_logger(__name__)

@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Any]

class MetadataAwareChunker:
    def __init__(self, settings=None):
        if settings is None:
            settings = get_settings()
        self.chunk_size = settings.knowledge.chunk_size
        self.chunk_overlap = settings.knowledge.chunk_overlap
        self.min_chunk_size = settings.knowledge.min_chunk_size

    def chunk_document(self, content: str, base_metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Bound source words, retaining overlap only within one page/section.

        Context prefixes add words; these are word budgets, not tokenizer limits.
        """
        if self.chunk_size <= 0 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_size must be positive and overlap smaller than chunk_size")
        if not 0 <= self.min_chunk_size <= self.chunk_size:
            raise ValueError("min_chunk_size must be between zero and chunk_size")
        base_metadata = base_metadata or {}
        chunks: List[Chunk] = []
        current = []
        page = 1
        heading = ""

        def emit():
            if current:
                chunks.append(self._create_chunk(current, base_metadata, page, heading))

        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            page_match = re.fullmatch(r"---\s*Page\s+(\d+)\s*---", line)
            heading_match = re.match(r"^#{1,6}\s+(.+)$", line)
            if page_match:
                emit()
                current = []
                page = int(page_match.group(1))
                continue
            if heading_match:
                emit()
                current = []
                heading = heading_match.group(1).strip()
            words = line.split()
            if (current and len(current) >= self.min_chunk_size
                    and len(current) + len(words) > self.chunk_size):
                emit()
                current = current[-self.chunk_overlap:] if self.chunk_overlap else []
            offset = 0
            while offset < len(words):
                if len(current) == self.chunk_size:
                    emit()
                    current = current[-self.chunk_overlap:] if self.chunk_overlap else []
                take = min(self.chunk_size - len(current), len(words) - offset)
                current.extend(words[offset:offset + take])
                offset += take
        emit()
        return chunks

    def _create_chunk(self, words: List[str], base_metadata: Dict[str, Any], page: int, heading: str) -> Chunk:
        meta = base_metadata.copy()
        meta["page"] = page
        if heading:
            meta["heading"] = heading
            
        chunk_text = " ".join(words)
        
        # Inject context prefix
        prefix = []
        if "title" in meta:
            prefix.append(f"Document: {meta['title']}")
        if heading:
            prefix.append(f"Section: {heading}")
        prefix.append(f"Page: {page}")
        
        context_prefix = " | ".join(prefix) + "\n\n"
        
        return Chunk(text=context_prefix + chunk_text, metadata=meta)
