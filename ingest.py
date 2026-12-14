"""Giai đoạn 1: Nạp sách (ưu tiên EPUB, hỗ trợ PDF & TXT) và cắt mảnh theo đoạn văn (0 token)."""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

from config import MAX_CHUNK_WORDS, MIN_CHUNK_WORDS
from db import get_conn


def semantic_paragraph_chunk(
    text: str,
    min_words: int = MIN_CHUNK_WORDS,
    max_words: int = MAX_CHUNK_WORDS,
) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    chunks: List[str] = []
    buffer: List[str] = []
    buf_words = 0

    for para in paragraphs:
        p_words = len(para.split())
        if p_words > max_words:
            if buffer:
                chunks.append("\n\n".join(buffer))
                buffer, buf_words = [], 0
            sentences = re.split(r"(?<=[.!?])\s+", para)
            s_buf: List[str] = []
            s_words = 0
            for sent in sentences:
                sw = len(sent.split())
                if s_buf and s_words + sw > max_words:
                    chunks.append(" ".join(s_buf))
                    s_buf, s_words = [sent], sw
                else:
                    s_buf.append(sent)
                    s_words += sw
            if s_buf:
                chunks.append(" ".join(s_buf))
            continue

        if buffer and buf_words + p_words > max_words and buf_words >= min_words:
            chunks.append("\n\n".join(buffer))
            buffer = [para]
            buf_words = p_words
        else:
            buffer.append(para)
            buf_words += p_words

    if buffer:
        if chunks and buf_words < min_words // 2:
            chunks[-1] = chunks[-1] + "\n\n" + "\n\n".join(buffer)
        else:
            chunks.append("\n\n".join(buffer))

    return chunks


def _parse_epub(file_path: Path) -> List[Tuple[str, str]]:
    import ebooklib
    from ebooklib import epub

    book = epub.read_epub(str(file_path))
    chapters: List[Tuple[str, str]] = []
    idx = 0
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        heading = soup.find(["h1", "h2", "h3"])
        title = heading.get_text(" ", strip=True) if heading else f"Phần {idx + 1}"
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        body = "\n\n".join(p for p in paras if p)
        if len(body.split()) >= 150:
            idx += 1
            chapters.append((title, body))
    return chapters


def _parse_pdf(
    file_path: Path, llm_client: Optional[object] = None
) -> Tuple[List[Tuple[str, str]], Dict[str, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages = [(p.extract_text() or "").strip() for p in reader.pages]

    rules: Dict[str, str] = {
        "chapter_regex": r"^(?:CHAPTER|Chapter|CHƯƠNG|Chương)\s+\d+.*$",
        "noise_regex": r"^\s*\d+\s*$",
    }
    if llm_client is not None and len(pages) >= 2:
        sample = "\n---PAGE---\n".join(pages[:5])
        learned = llm_client.learn_pdf_cleaning_rules(sample)
        if learned.get("chapter_regex"):
            rules["chapter_regex"] = learned["chapter_regex"]
        if learned.get("noise_regex"):
            rules["noise_regex"] = learned["noise_regex"]

    cleaned_lines: List[str] = []
    noise_pat = re.compile(rules["noise_regex"])
    for page in pages:
        for line in page.splitlines():
            if not noise_pat.match(line.strip()):
                cleaned_lines.append(line)
        cleaned_lines.append("")

    full_text = "\n".join(cleaned_lines)
    chapters = _split_text_into_chapters(full_text, rules["chapter_regex"], min_chapter_words=180)
    return chapters, rules


def _split_text_into_chapters(text: str, chapter_regex: str, min_chapter_words: int = 50) -> List[Tuple[str, str]]:
    try:
        pat = re.compile(chapter_regex, re.MULTILINE)
    except re.error:
        pat = re.compile(r"^(?:CHAPTER|Chapter|CHƯƠNG|Chương)\s+\d+.*$", re.MULTILINE)

    matches = list(pat.finditer(text))
    if not matches:
        return [("Chương 1", text.strip())]

    chapters: List[Tuple[str, str]] = []
    for i, m in enumerate(matches):
        title = m.group(0).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        # Bỏ qua các dòng Mục lục (Table of Contents) chỉ có vài từ giữa các tiêu đề
        if len(body.split()) >= min_chapter_words:
            chapters.append((title, body))

    # Nếu toàn bộ file rất ngắn (như bài mẫu), giữ nguyên lọc lỏng hơn
    if not chapters:
        for i, m in enumerate(matches):
            title = m.group(0).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if len(body.split()) >= 30:
                chapters.append((title, body))

    if not chapters:
        return [("Chương 1", text.strip())]
    return chapters


def ingest_book(
    file_path: Path,
    title: str,
    author: str = "",
    pillar: str = "tu_duy_he_thong_va_inversion",
    llm_client: Optional[object] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, int]:
    ext = file_path.suffix.lower().lstrip(".")
    rules: Dict[str, str] = {}

    if ext == "epub":
        chapters = _parse_epub(file_path)
    elif ext == "pdf":
        chapters, rules = _parse_pdf(file_path, llm_client=llm_client)
    else:
        raw = file_path.read_text(encoding="utf-8")
        chapters = _split_text_into_chapters(
            raw, r"^(?:#+\s+|CHAPTER\s+\d+|Chapter\s+\d+|Chương\s+\d+).*$"
        )

    conn = get_conn(db_path)
    book_id = conn.insert_returning_id(
        """
        INSERT INTO books (title, author, pillar, source_path, file_type, cleaning_regex_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (title, author, pillar, str(file_path), ext, json.dumps(rules, ensure_ascii=False)),
    )

    total_chunks = 0
    for ch_idx, (ch_title, ch_body) in enumerate(chapters, start=1):
        status = "pretest" if ch_idx == 1 else "locked"
        conn.execute(
            """
            INSERT INTO chapters (book_id, chapter_num, title, status)
            VALUES (?, ?, ?, ?)
            """,
            (book_id, ch_idx, ch_title, status),
        )
        chunks = semantic_paragraph_chunk(ch_body)
        for ck_idx, ck_text in enumerate(chunks, start=1):
            conn.execute(
                """
                INSERT INTO chunks (book_id, chapter_num, chunk_idx, raw_text, word_count)
                VALUES (?, ?, ?, ?, ?)
                """,
                (book_id, ch_idx, ck_idx, ck_text, len(ck_text.split())),
            )
            total_chunks += 1

    conn.commit()
    conn.close()
    return {"book_id": book_id, "chapters": len(chapters), "chunks": total_chunks}