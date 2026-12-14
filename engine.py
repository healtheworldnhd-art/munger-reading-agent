"""Lõi điều phối Hybrid: Ghép ngữ cảnh ~400 token, Cache 0 token, Cổng Mastery Gate 80%."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import CONDITIONAL_SCORE, PASS_SCORE, PROFILE_PATH
from src.db import (
    DBConnection,
    get_conn,
    get_recent_errors,
    load_profile,
    log_errors,
    match_glossary,
    match_mental_models,
    save_profile,
    upsert_glossary,
)
from src.llm_client import HybridLLMClient


def determine_adaptive_tier(pretest_percent: float) -> int:
    if pretest_percent < 40.0:
        return 1
    if pretest_percent <= 75.0:
        return 2
    return 3


def evaluate_mastery_gate(
    mcq_score: float,
    case_score: float,
    summary_score: float,
    core_errors: int,
) -> Dict[str, Any]:
    total = round(mcq_score + case_score + summary_score, 1)
    if total >= PASS_SCORE and core_errors == 0:
        decision = "PASS"
        next_status = "passed"
    elif (total >= CONDITIONAL_SCORE and core_errors <= 1) or (
        total >= PASS_SCORE and core_errors == 1
    ):
        decision = "CONDITIONAL"
        next_status = "remediation"
    else:
        decision = "REREAD"
        next_status = "reading"
    return {
        "total_score": total,
        "core_errors": core_errors,
        "decision": decision,
        "next_status": next_status,
    }


class ReadingEngine:
    def __init__(
        self,
        llm: HybridLLMClient,
        db_path: Optional[Path] = None,
        profile_path: Path = PROFILE_PATH,
    ):
        self.llm = llm
        self.db_path = db_path
        self.profile_path = profile_path

    def _conn(self) -> DBConnection:
        return get_conn(self.db_path)

    def build_compact_context(
        self, conn: DBConnection, book_id: int, chapter_num: int, chunk_row: Dict[str, Any]
    ) -> Dict[str, Any]:
        ch = conn.execute(
            "SELECT adaptive_tier, title FROM chapters WHERE book_id = ? AND chapter_num = ?",
            (book_id, chapter_num),
        ).fetchone()
        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM chunks WHERE book_id = ? AND chapter_num = ?",
            (book_id, chapter_num),
        ).fetchone()
        total_chunks = total_row["cnt"]

        return {
            "vi_tri": f"Chương {chapter_num} ({ch['title']}) - Mảnh {chunk_row['chunk_idx']}/{total_chunks}",
            "tang_nang_luc": ch["adaptive_tier"],
            "tu_dien_da_khoa": match_glossary(conn, book_id, chunk_row["raw_text"]),
            "mo_hinh_lien_quan": match_mental_models(conn, chunk_row["raw_text"], limit=2),
            "loi_sai_gan_nhat": get_recent_errors(conn, book_id, chapter_num, limit=3),
            "doan_van_goc": chunk_row["raw_text"],
        }

    def get_or_generate_chunk_lesson(
        self, book_id: int, chapter_num: int, chunk_idx: int
    ) -> Dict[str, Any]:
        conn = self._conn()
        row = conn.execute(
            """
            SELECT * FROM chunks
            WHERE book_id = ? AND chapter_num = ? AND chunk_idx = ?
            """,
            (book_id, chapter_num, chunk_idx),
        ).fetchone()
        if row is None:
            conn.close()
            raise ValueError("Không tìm thấy mảnh đọc.")

        if row["cached_translation"] and row["cached_quiz_json"]:
            quiz = json.loads(row["cached_quiz_json"])
            conn.close()
            return {
                "chunk_id": row["id"],
                "from_cache": True,
                "ban_dich": row["cached_translation"],
                "kien_thuc_bo_tro": row["cached_background"] or "",
                "cau_trac_nghiem": quiz["cau_trac_nghiem"],
                "cau_tra_loi_ngan": quiz["cau_tra_loi_ngan"],
            }

        ctx = self.build_compact_context(conn, book_id, chapter_num, row)
        result = self.llm.process_reading_chunk(ctx)

        upsert_glossary(conn, book_id, result.get("tu_moi_can_luu", {}))
        quiz_payload = {
            "cau_trac_nghiem": result["cau_trac_nghiem"],
            "cau_tra_loi_ngan": result["cau_tra_loi_ngan"],
        }
        conn.execute(
            """
            UPDATE chunks
            SET cached_translation = ?, cached_background = ?, cached_quiz_json = ?
            WHERE id = ?
            """,
            (
                result["ban_dich"],
                result.get("kien_thuc_bo_tro", ""),
                json.dumps(quiz_payload, ensure_ascii=False),
                row["id"],
            ),
        )
        conn.commit()
        conn.close()
        return {
            "chunk_id": row["id"],
            "from_cache": False,
            "ban_dich": result["ban_dich"],
            "kien_thuc_bo_tro": result.get("kien_thuc_bo_tro", ""),
            "cau_trac_nghiem": result["cau_trac_nghiem"],
            "cau_tra_loi_ngan": result["cau_tra_loi_ngan"],
        }

    def record_pretest_result(
        self, book_id: int, chapter_num: int, correct: int, total: int, missed_concepts: List[str]
    ) -> Dict[str, Any]:
        percent = round((correct / max(total, 1)) * 100.0, 1)
        tier = determine_adaptive_tier(percent)
        conn = self._conn()
        conn.execute(
            """
            UPDATE chapters
            SET pretest_score = ?, adaptive_tier = ?, status = 'reading'
            WHERE book_id = ? AND chapter_num = ?
            """,
            (percent, tier, book_id, chapter_num),
        )
        if missed_concepts:
            log_errors(conn, book_id, chapter_num, missed_concepts, review_delay_chapters=0)
        conn.commit()
        conn.close()
        return {"pretest_percent": percent, "adaptive_tier": tier}

    def apply_chapter_exam_outcome(
        self,
        book_id: int,
        chapter_num: int,
        mcq_correct: int,
        mcq_total: int,
        mcq_core_errors: int,
        case_grade: Dict[str, Any],
        summary_grade: Dict[str, Any],
        new_mental_model: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        mcq_score = (mcq_correct / max(mcq_total, 1)) * 40.0
        case_score = float(case_grade.get("score", 0))
        summary_score = float(summary_grade.get("score", 0))
        core_errors = mcq_core_errors + (1 if case_grade.get("sai_khai_niem_loi") else 0)

        gate = evaluate_mastery_gate(mcq_score, case_score, summary_score, core_errors)
        conn = self._conn()
        book = conn.execute("SELECT title, pillar FROM books WHERE id = ?", (book_id,)).fetchone()
        ch = conn.execute(
            "SELECT adaptive_tier, attempt_count FROM chapters WHERE book_id = ? AND chapter_num = ?",
            (book_id, chapter_num),
        ).fetchone()

        new_tier = ch["adaptive_tier"]
        if gate["decision"] == "REREAD":
            new_tier = max(1, ch["adaptive_tier"] - 1)
            conn.execute(
                "UPDATE chunks SET status = 'needs_review' WHERE book_id = ? AND chapter_num = ?",
                (book_id, chapter_num),
            )

        conn.execute(
            """
            UPDATE chapters
            SET final_score = ?, status = ?, adaptive_tier = ?, attempt_count = attempt_count + 1
            WHERE book_id = ? AND chapter_num = ?
            """,
            (gate["total_score"], gate["next_status"], new_tier, book_id, chapter_num),
        )

        new_errors = list(case_grade.get("lo_hong_moi", [])) + list(
            summary_grade.get("lo_hong_moi", [])
        )
        if new_errors:
            log_errors(conn, book_id, chapter_num, new_errors, review_delay_chapters=1)

        if gate["decision"] == "PASS":
            conn.execute(
                """
                UPDATE chapters SET status = 'pretest'
                WHERE book_id = ? AND chapter_num = ? AND status = 'locked'
                """,
                (book_id, chapter_num + 1),
            )
            conn.execute(
                "UPDATE books SET current_chapter = ? WHERE id = ?",
                (chapter_num + 1, book_id),
            )
            if new_mental_model and new_mental_model.get("name"):
                mm_sql = (
                    """
                    INSERT INTO mental_models
                    (name, domain, one_line_summary, keywords, mastery_level, source_book)
                    VALUES (?, ?, ?, ?, 2, ?)
                    ON CONFLICT (name) DO NOTHING
                    """
                    if conn.is_postgres
                    else """
                    INSERT OR IGNORE INTO mental_models
                    (name, domain, one_line_summary, keywords, mastery_level, source_book)
                    VALUES (?, ?, ?, ?, 2, ?)
                    """
                )
                conn.execute(
                    mm_sql,
                    (
                        new_mental_model["name"],
                        new_mental_model.get("domain", book["pillar"]),
                        new_mental_model.get("one_line_summary", ""),
                        new_mental_model.get("keywords", ""),
                        book["title"],
                    ),
                )
        pillar_to_bump = book["pillar"] if gate["decision"] == "PASS" else None
        conn.commit()
        conn.close()

        if pillar_to_bump:
            profile = load_profile(self.profile_path, self.db_path)
            pillars = profile.setdefault("diem_tru_cot", {})
            pillars[pillar_to_bump] = min(5, int(pillars.get(pillar_to_bump, 1)) + 1)
            save_profile(profile, self.profile_path, self.db_path)
        return gate
