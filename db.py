"""Lớp Code Logic (0 token): Hỗ trợ song song Cloud PostgreSQL (Neon) và SQLite cục bộ."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import DB_PATH, PROFILE_PATH, get_secret

INITIAL_MENTAL_MODELS = [
    (
        "Incentive-Caused Bias (Thiên kiến do động cơ)",
        "tam_ly_hanh_vi_va_dong_co",
        "Động cơ khuyến khích chi phối mạnh mẽ hành vi và khiến cả người tốt tự hợp lý hóa lợi ích riêng.",
        "incentive,dong co,loi ich,commission,bias,fee,tu van",
        1,
        "Chẩn đoán đầu vào",
    ),
    (
        "Inversion (Tư duy ngược)",
        "tu_duy_he_thong_va_inversion",
        "Thay vì chỉ tìm cách thành công, hãy xác định điều chắc chắn gây thất bại để thiết kế rào cản né tránh.",
        "inversion,nguoc,that bai,avoid,failure,risk,rui ro",
        2,
        "Chẩn đoán đầu vào",
    ),
    (
        "Base Rate Neglect (Bỏ qua tỷ lệ nền)",
        "xac_suat_va_tu_duy_dinh_luong",
        "Đánh giá xác suất mà quên tỷ lệ gốc trong tổng thể sẽ dẫn tới kết luận sai lệch nghiêm trọng.",
        "base rate,xac suat,probability,ty le,bayes,false positive,thong ke",
        1,
        "Chẩn đoán đầu vào",
    ),
]


class DBConnection:
    """Wrapper thống nhất cú pháp giữa SQLite (local) và PostgreSQL (Cloud)."""

    def __init__(self, conn: Any, is_postgres: bool):
        self.conn = conn
        self.is_postgres = is_postgres

    def _adapt_sql(self, sql: str) -> str:
        if not self.is_postgres:
            return sql
        return sql.replace("?", "%s")

    def execute(self, sql: str, params: tuple = ()) -> Any:
        adapted = self._adapt_sql(sql)
        if self.is_postgres:
            cur = self.conn.cursor()
            cur.execute(adapted, params)
            return cur
        return self.conn.execute(adapted, params)

    def insert_returning_id(self, sql: str, params: tuple = ()) -> int:
        if self.is_postgres:
            adapted = self._adapt_sql(sql).rstrip().rstrip(";") + " RETURNING id"
            cur = self.conn.cursor()
            cur.execute(adapted, params)
            row = cur.fetchone()
            return int(row["id"])
        cur = self.conn.execute(sql, params)
        return int(cur.lastrowid)

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def is_cloud_db(db_path: Optional[Path] = None) -> bool:
    if db_path is not None:
        return False
    url = get_secret("DATABASE_URL")
    return url.startswith("postgres://") or url.startswith("postgresql://")


def get_conn(db_path: Optional[Path] = None) -> DBConnection:
    if is_cloud_db(db_path):
        import psycopg2
        from psycopg2.extras import RealDictCursor

        url = get_secret("DATABASE_URL")
        pg_conn = psycopg2.connect(url, cursor_factory=RealDictCursor)
        return DBConnection(pg_conn, is_postgres=True)

    target = db_path or DB_PATH
    sq_conn = sqlite3.connect(str(target))
    sq_conn.row_factory = sqlite3.Row
    sq_conn.execute("PRAGMA foreign_keys = ON;")
    return DBConnection(sq_conn, is_postgres=False)


def init_db(db_path: Optional[Path] = None) -> None:
    conn = get_conn(db_path)
    pk = "SERIAL PRIMARY KEY" if conn.is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"

    statements = [
        f"""
        CREATE TABLE IF NOT EXISTS books (
            id {pk},
            title TEXT NOT NULL,
            author TEXT DEFAULT '',
            pillar TEXT DEFAULT 'tu_duy_he_thong_va_inversion',
            source_path TEXT DEFAULT '',
            file_type TEXT DEFAULT 'txt',
            cleaning_regex_json TEXT DEFAULT '{{}}',
            current_chapter INTEGER DEFAULT 1,
            status TEXT DEFAULT 'active',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS chapters (
            id {pk},
            book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
            chapter_num INTEGER NOT NULL,
            title TEXT NOT NULL,
            status TEXT DEFAULT 'locked',
            pretest_score REAL DEFAULT NULL,
            adaptive_tier INTEGER DEFAULT 1,
            final_score REAL DEFAULT NULL,
            attempt_count INTEGER DEFAULT 0,
            UNIQUE(book_id, chapter_num)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id {pk},
            book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
            chapter_num INTEGER NOT NULL,
            chunk_idx INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            word_count INTEGER NOT NULL,
            cached_translation TEXT DEFAULT NULL,
            cached_background TEXT DEFAULT NULL,
            cached_quiz_json TEXT DEFAULT NULL,
            status TEXT DEFAULT 'pending',
            UNIQUE(book_id, chapter_num, chunk_idx)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS glossary (
            id {pk},
            book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
            term_en TEXT NOT NULL,
            term_vi TEXT NOT NULL,
            note TEXT DEFAULT '',
            UNIQUE(book_id, term_en)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS mental_models (
            id {pk},
            name TEXT UNIQUE NOT NULL,
            domain TEXT NOT NULL,
            one_line_summary TEXT NOT NULL,
            keywords TEXT DEFAULT '',
            mastery_level INTEGER DEFAULT 1,
            source_book TEXT DEFAULT ''
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS error_log (
            id {pk},
            book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
            chapter_num INTEGER NOT NULL,
            chunk_id INTEGER DEFAULT NULL,
            concept TEXT NOT NULL,
            reason TEXT DEFAULT '',
            review_after_chapter INTEGER DEFAULT 1,
            resolved INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS sessions (
            id {pk},
            book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
            started_at TEXT NOT NULL,
            ended_at TEXT DEFAULT NULL,
            target_minutes INTEGER DEFAULT 45,
            chunks_done INTEGER DEFAULT 0
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS user_profile_store (
            id INTEGER PRIMARY KEY,
            data_json TEXT NOT NULL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """,
    ]

    for stmt in statements:
        conn.execute(stmt)

    for model in INITIAL_MENTAL_MODELS:
        if conn.is_postgres:
            conn.execute(
                """
                INSERT INTO mental_models
                (name, domain, one_line_summary, keywords, mastery_level, source_book)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (name) DO NOTHING
                """,
                model,
            )
        else:
            conn.execute(
                """
                INSERT OR IGNORE INTO mental_models
                (name, domain, one_line_summary, keywords, mastery_level, source_book)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                model,
            )

    conn.commit()
    conn.close()


def _default_profile(profile_path: Path = PROFILE_PATH) -> Dict[str, Any]:
    if profile_path.exists():
        return json.loads(profile_path.read_text(encoding="utf-8"))
    return {
        "version": "1.0",
        "muc_tieu": "Xây dựng mạng lưới mô hình tư duy Charlie Munger từ gốc rễ",
        "tang_nang_luc_chung": 1,
        "diem_tru_cot": {
            "tu_duy_he_thong_va_inversion": 2,
            "tam_ly_hanh_vi_va_dong_co": 1,
            "xac_suat_va_tu_duy_dinh_luong": 1,
        },
        "thoi_gian_phien_phut": 45,
    }


def load_profile(
    profile_path: Path = PROFILE_PATH, db_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Đọc hồ sơ từ Cloud DB (nếu đang chạy Cloud) để không bị mất khi server ngủ."""
    conn = get_conn(db_path)
    row = conn.execute("SELECT data_json FROM user_profile_store WHERE id = 1").fetchone()
    if row:
        conn.close()
        return json.loads(row["data_json"])

    profile = _default_profile(profile_path)
    conn.execute(
        """
        INSERT INTO user_profile_store (id, data_json, updated_at)
        VALUES (1, ?, ?)
        ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json
        """
        if not conn.is_postgres
        else """
        INSERT INTO user_profile_store (id, data_json, updated_at)
        VALUES (1, ?, ?)
        ON CONFLICT (id) DO UPDATE SET data_json = EXCLUDED.data_json
        """,
        (json.dumps(profile, ensure_ascii=False), datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    return profile


def save_profile(
    profile: Dict[str, Any],
    profile_path: Path = PROFILE_PATH,
    db_path: Optional[Path] = None,
) -> None:
    data_str = json.dumps(profile, ensure_ascii=False, indent=2)
    if profile_path.parent.exists():
        try:
            profile_path.write_text(data_str, encoding="utf-8")
        except Exception:
            pass
    conn = get_conn(db_path)
    sql = (
        """
        INSERT INTO user_profile_store (id, data_json, updated_at)
        VALUES (1, ?, ?)
        ON CONFLICT (id) DO UPDATE SET data_json = EXCLUDED.data_json, updated_at = EXCLUDED.updated_at
        """
        if conn.is_postgres
        else """
        INSERT INTO user_profile_store (id, data_json, updated_at)
        VALUES (1, ?, ?)
        ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json, updated_at = excluded.updated_at
        """
    )
    conn.execute(sql, (data_str, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def match_glossary(conn: DBConnection, book_id: int, text: str) -> Dict[str, str]:
    text_lower = text.lower()
    rows = conn.execute(
        "SELECT term_en, term_vi FROM glossary WHERE book_id = ?", (book_id,)
    ).fetchall()
    return {r["term_en"]: r["term_vi"] for r in rows if r["term_en"].lower() in text_lower}


def upsert_glossary(
    conn: DBConnection, book_id: int, terms: Dict[str, str]
) -> None:
    sql = (
        """
        INSERT INTO glossary (book_id, term_en, term_vi)
        VALUES (?, ?, ?)
        ON CONFLICT (book_id, term_en) DO UPDATE SET term_vi = EXCLUDED.term_vi
        """
        if conn.is_postgres
        else """
        INSERT INTO glossary (book_id, term_en, term_vi)
        VALUES (?, ?, ?)
        ON CONFLICT(book_id, term_en) DO UPDATE SET term_vi = excluded.term_vi
        """
    )
    for term_en, term_vi in terms.items():
        if term_en and term_vi:
            conn.execute(sql, (book_id, term_en.strip(), term_vi.strip()))
    conn.commit()


def match_mental_models(
    conn: DBConnection, text: str, limit: int = 2
) -> List[Dict[str, str]]:
    text_lower = text.lower()
    rows = conn.execute(
        "SELECT name, domain, one_line_summary, keywords, mastery_level FROM mental_models"
    ).fetchall()
    scored = []
    for row in rows:
        kws = [k.strip().lower() for k in row["keywords"].split(",") if k.strip()]
        hits = sum(1 for kw in kws if kw in text_lower)
        if hits > 0:
            scored.append((hits, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored and rows:
        scored = [(0, rows[0])]
    return [{"name": r["name"], "summary": r["one_line_summary"]} for _, r in scored[:limit]]


def get_recent_errors(
    conn: DBConnection, book_id: int, current_chapter: int, limit: int = 3
) -> List[str]:
    rows = conn.execute(
        """
        SELECT concept, reason FROM error_log
        WHERE book_id = ? AND resolved = 0 AND review_after_chapter <= ?
        ORDER BY id DESC LIMIT ?
        """,
        (book_id, current_chapter, limit),
    ).fetchall()
    return [
        f"{r['concept']}: {r['reason']}" if r["reason"] else r["concept"]
        for r in rows
    ]


def log_errors(
    conn: DBConnection,
    book_id: int,
    chapter_num: int,
    concepts: List[str],
    chunk_id: Optional[int] = None,
    review_delay_chapters: int = 1,
) -> None:
    for c in concepts:
        if not c or not c.strip():
            continue
        conn.execute(
            """
            INSERT INTO error_log (book_id, chapter_num, chunk_id, concept, review_after_chapter)
            VALUES (?, ?, ?, ?, ?)
            """,
            (book_id, chapter_num, chunk_id, c.strip(), chapter_num + review_delay_chapters),
        )
    conn.commit()
