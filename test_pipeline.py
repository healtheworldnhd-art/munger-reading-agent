"""Kiểm thử tự động lớp Code Logic (0 token) & tương thích Cloud DB."""

import tempfile
import unittest
from pathlib import Path

from src.db import get_conn, init_db, load_profile, match_glossary, match_mental_models
from src.engine import ReadingEngine, determine_adaptive_tier, evaluate_mastery_gate
from src.ingest import ingest_book
from src.llm_client import HybridLLMClient


class TestCloudReadyAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test.db"
        self.profile_path = Path(self.tmp.name) / "profile.json"
        self.profile_path.write_text(
            Path(__file__).resolve().parent.parent.joinpath("user_profile.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        init_db(self.db_path)
        self.llm = HybridLLMClient(mock=True)
        self.engine = ReadingEngine(
            llm=self.llm, db_path=self.db_path, profile_path=self.profile_path
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_hybrid_cycle(self):
        sample = Path(__file__).resolve().parent.parent / "sample_book" / "chapter1_map_territory.txt"
        res = ingest_book(sample, title="Mental Models Sample", db_path=self.db_path)
        self.assertEqual(res["chapters"], 2)
        book_id = res["book_id"]

        pre = self.engine.record_pretest_result(book_id, 1, 1, 4, ["Map vs Territory"])
        self.assertEqual(pre["adaptive_tier"], 1)

        l1 = self.engine.get_or_generate_chunk_lesson(book_id, 1, 1)
        self.assertFalse(l1["from_cache"])
        l2 = self.engine.get_or_generate_chunk_lesson(book_id, 1, 1)
        self.assertTrue(l2["from_cache"])

        conn = get_conn(self.db_path)
        self.assertIn("Map", match_glossary(conn, book_id, "The map is not the territory."))
        self.assertGreaterEqual(len(match_mental_models(conn, "Avoid failure using incentive analysis.")), 1)
        conn.close()

        exam = self.llm.generate_chapter_exam("Ch 1", "text", 1)
        gate = self.engine.apply_chapter_exam_outcome(
            book_id=book_id,
            chapter_num=1,
            mcq_correct=4,
            mcq_total=4,
            mcq_core_errors=0,
            case_grade={"score": 34, "sai_khai_niem_loi": False, "lo_hong_moi": []},
            summary_grade={"score": 16, "sai_khai_niem_loi": False, "lo_hong_moi": []},
            new_mental_model=exam["new_mental_model"],
        )
        self.assertEqual(gate["decision"], "PASS")
        self.assertEqual(
            load_profile(self.profile_path, self.db_path)["diem_tru_cot"]["tu_duy_he_thong_va_inversion"],
            3,
        )

        self.assertEqual(determine_adaptive_tier(20), 1)
        self.assertEqual(evaluate_mastery_gate(40, 32, 16, 0)["decision"], "PASS")


if __name__ == "__main__":
    unittest.main()
