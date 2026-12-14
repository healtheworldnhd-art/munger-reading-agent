#!/usr/bin/env python3
"""Giao diện Web tối ưu cho iPhone & Mac (Streamlit Cloud + Neon PostgreSQL)."""

import tempfile
import time
from pathlib import Path

import streamlit as st

from config import DEFAULT_SESSION_MINUTES, ROOT_DIR, get_secret
from db import get_conn, init_db, is_cloud_db, load_profile, log_errors, save_profile
from engine import ReadingEngine
from ingest import ingest_book
from llm_client import HybridLLMClient

st.set_page_config(
    page_title="Munger Reading Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    .reading-card {
        background-color: #faf8f5;
        color: #1f2328;
        padding: 1.25rem 1.4rem;
        border-radius: 14px;
        border: 1px solid #e6e1d6;
        font-size: 1.06rem;
        line-height: 1.78;
        margin-bottom: 1rem;
    }
    .background-box {
        background-color: #eef6ff;
        color: #16324f;
        padding: 1rem 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #3186ff;
        font-size: 0.96rem;
        line-height: 1.65;
        margin-bottom: 1rem;
    }
    .badge-cache {
        display: inline-block;
        background: #e6f4ea;
        color: #137333;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-llm {
        display: inline-block;
        background: #e8f0fe;
        color: #1967d2;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    textarea, input {
        font-size: 16px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

init_db()

if "session_start" not in st.session_state:
    st.session_state.session_start = time.time()

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("📚 Munger Agent")
    db_badge = "☁️ Cloud DB (Neon)" if is_cloud_db() else "💻 Local SQLite"
    st.caption(f"Lưu trữ: **{db_badge}**")

    secret_key = get_secret("GEMINI_API_KEY")
    use_demo = st.toggle("Chế độ Demo (0 API Key)", value=(not bool(secret_key)))
    api_key_input = secret_key
    if not use_demo and not secret_key:
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Dán API Key (hoặc lưu vào Secrets)",
        )

    st.divider()
    elapsed_min = int((time.time() - st.session_state.session_start) / 60)
    st.caption(f"⏱️ Phiên đọc: **{elapsed_min} / {DEFAULT_SESSION_MINUTES} phút**")
    st.progress(min(1.0, elapsed_min / max(DEFAULT_SESSION_MINUTES, 1)))
    if st.button("Đặt lại đồng hồ phiên", use_container_width=True):
        st.session_state.session_start = time.time()
        st.rerun()

    st.divider()
    conn = get_conn()
    books = conn.execute("SELECT id, title, current_chapter FROM books ORDER BY id DESC").fetchall()
    conn.close()

    selected_book_id = None
    if books:
        book_map = {f"[{b['id']}] {b['title']} (Ch.{b['current_chapter']})": b["id"] for b in books}
        chosen_label = st.selectbox("Sách đang học", list(book_map.keys()))
        selected_book_id = book_map[chosen_label]
        if st.button("🗑️ Xóa cuốn sách này", use_container_width=True):
            conn = get_conn()
            conn.execute("DELETE FROM books WHERE id = ?", (selected_book_id,))
            conn.commit()
            conn.close()
            st.toast("Đã xóa cuốn sách khỏi kho!")
            st.rerun()
    else:
        st.info("Chưa có sách. Hãy sang tab **📥 Nạp sách** để thêm sách mẫu hoặc file EPUB/PDF.")

llm_client = HybridLLMClient(mock=use_demo, api_key=api_key_input)
engine = ReadingEngine(llm=llm_client)

tab_read, tab_exam, tab_ingest, tab_profile = st.tabs(
    [
        "📖 Đọc 45'",
        "📝 Thi 80%",
        "📥 Nạp sách",
        "🧠 Munger",
    ]
)

# ---------------- TAB 1: READING SESSION ----------------
with tab_read:
    if not selected_book_id:
        st.info("Hãy vào tab **📥 Nạp sách** để nạp sách mẫu 1 chạm hoặc tải file EPUB/PDF lên.")
    else:
        conn = get_conn()
        book = conn.execute("SELECT * FROM books WHERE id = ?", (selected_book_id,)).fetchone()
        ch_num = book["current_chapter"]
        ch = conn.execute(
            "SELECT * FROM chapters WHERE book_id = ? AND chapter_num = ?",
            (selected_book_id, ch_num),
        ).fetchone()

        if not ch:
            st.success("🎉 Bạn đã hoàn thành toàn bộ các chương của cuốn sách này!")
            conn.close()
        elif ch["status"] == "pretest":
            first_chunk = conn.execute(
                "SELECT raw_text FROM chunks WHERE book_id = ? AND chapter_num = ? ORDER BY chunk_idx LIMIT 1",
                (selected_book_id, ch_num),
            ).fetchone()
            conn.close()

            st.subheader(f"Pre-test — Chương {ch_num}: {ch['title']}")
            st.caption("Đo nhanh nền tảng đầu chương để chọn tầng đọc phù hợp (Tầng 1 / 2 / 3).")

            pre_key = f"pretest_{selected_book_id}_{ch_num}"
            if pre_key not in st.session_state:
                profile = load_profile()
                with st.spinner("Đang tạo 4 câu chẩn đoán..."):
                    st.session_state[pre_key] = engine.llm.generate_pretest(
                        ch["title"],
                        first_chunk["raw_text"],
                        profile.get("tang_nang_luc_chung", 1),
                    )

            pretest = st.session_state[pre_key]
            with st.form(f"form_{pre_key}"):
                user_answers = {}
                for q in pretest["questions"]:
                    opts = [f"{k}. {v}" for k, v in q["options"].items()]
                    picked = st.radio(f"**Câu {q['id']}:** {q['question']}", opts, key=f"{pre_key}_q{q['id']}")
                    user_answers[q["id"]] = picked.split(".")[0].strip()
                submitted = st.form_submit_button("Nộp bài Pre-test", type="primary", use_container_width=True)

            if submitted:
                correct = 0
                missed = []
                for q in pretest["questions"]:
                    if user_answers[q["id"]].upper() == q["answer"].upper():
                        correct += 1
                    else:
                        missed.append(q.get("concept", "Khái niệm nền"))
                res = engine.record_pretest_result(
                    selected_book_id, ch_num, correct, len(pretest["questions"]), missed
                )
                st.success(
                    f"Kết quả: **{correct}/{len(pretest['questions'])} ({res['pretest_percent']}%)** "
                    f"→ Xếp **Tầng {res['adaptive_tier']}**."
                )
                del st.session_state[pre_key]
                time.sleep(0.6)
                st.rerun()
        else:
            total_chunks = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE book_id = ? AND chapter_num = ?",
                (selected_book_id, ch_num),
            ).fetchone()["cnt"]
            done_chunks = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE book_id = ? AND chapter_num = ? AND status = 'completed'",
                (selected_book_id, ch_num),
            ).fetchone()["cnt"]
            next_chunk = conn.execute(
                """
                SELECT * FROM chunks
                WHERE book_id = ? AND chapter_num = ? AND status IN ('pending', 'needs_review')
                ORDER BY chunk_idx LIMIT 1
                """,
                (selected_book_id, ch_num),
            ).fetchone()
            conn.close()

            st.subheader(f"Chương {ch_num}: {ch['title']} (Tầng {ch['adaptive_tier']})")
            st.progress(done_chunks / max(total_chunks, 1), text=f"Tiến độ: {done_chunks}/{total_chunks} mảnh")

            if not next_chunk:
                st.success(
                    f"🎉 Xong toàn bộ {total_chunks} mảnh Chương {ch_num}! "
                    "Mời bạn chuyển sang tab **📝 Thi 80%** để mở khóa chương tiếp theo."
                )
            else:
                with st.spinner("Đang nạp mảnh đọc..."):
                    lesson = engine.get_or_generate_chunk_lesson(
                        selected_book_id, ch_num, next_chunk["chunk_idx"]
                    )

                badge_html = (
                    '<span class="badge-cache">⚡ CACHE • 0 TOKEN</span>'
                    if lesson["from_cache"]
                    else '<span class="badge-llm">🤖 FLASH • ĐÃ LƯU CACHE</span>'
                )
                st.markdown(
                    f"**Mảnh {next_chunk['chunk_idx']}/{total_chunks}** &nbsp; {badge_html}",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="reading-card">{lesson["ban_dich"]}</div>',
                    unsafe_allow_html=True,
                )
                if lesson["kien_thuc_bo_tro"]:
                    st.markdown(
                        f'<div class="background-box"><strong>💡 Kiến thức nền:</strong><br>{lesson["kien_thuc_bo_tro"]}</div>',
                        unsafe_allow_html=True,
                    )

                with st.expander("Xem đoạn gốc"):
                    st.write(next_chunk["raw_text"])

                mcq = lesson["cau_trac_nghiem"]
                ck_key = f"chunk_{next_chunk['id']}"
                with st.form(f"form_{ck_key}"):
                    st.markdown("#### Chốt 1: Trắc nghiệm (0 token)")
                    mcq_opts = [f"{k}. {v}" for k, v in mcq["options"].items()]
                    picked_mcq = st.radio(mcq["question"], mcq_opts, key=f"{ck_key}_mcq")

                    st.markdown("#### Chốt 2: Trả lời ngắn (1–3 câu)")
                    st.write(lesson["cau_tra_loi_ngan"])
                    short_ans = st.text_area("Diễn đạt bằng lời của bạn:", height=100, key=f"{ck_key}_short")

                    submit_chunk = st.form_submit_button("Kiểm tra & Nhận xét", type="primary", use_container_width=True)

                if submit_chunk:
                    chosen_letter = picked_mcq.split(".")[0].strip().upper()
                    mcq_ok = chosen_letter == mcq["answer"].upper()
                    with st.spinner("Đang chấm câu trả lời..."):
                        grade = engine.llm.grade_short_answer(
                            lesson["cau_tra_loi_ngan"], short_ans, next_chunk["raw_text"], max_points=10
                        )
                    st.session_state[f"feedback_{ck_key}"] = {
                        "mcq_ok": mcq_ok,
                        "mcq_ans": mcq["answer"],
                        "mcq_concept": mcq.get("concept", "Trắc nghiệm"),
                        "grade": grade,
                    }

                fb = st.session_state.get(f"feedback_{ck_key}")
                if fb:
                    if fb["mcq_ok"]:
                        st.success("✅ Trắc nghiệm: Chính xác!")
                    else:
                        st.error(f"❌ Trắc nghiệm: Chưa đúng (Đáp án chuẩn: **{fb['mcq_ans']}**).")
                    st.info(f"**Điểm tư duy: {fb['grade']['score']}/10** — {fb['grade']['nhan_xet']}")

                    if st.button("Sang mảnh tiếp theo →", type="primary", use_container_width=True):
                        conn = get_conn()
                        if not fb["mcq_ok"]:
                            log_errors(conn, selected_book_id, ch_num, [fb["mcq_concept"]], next_chunk["id"])
                        if fb["grade"].get("lo_hong_moi"):
                            log_errors(conn, selected_book_id, ch_num, fb["grade"]["lo_hong_moi"], next_chunk["id"])
                        conn.execute("UPDATE chunks SET status = 'completed' WHERE id = ?", (next_chunk["id"],))
                        conn.commit()
                        conn.close()
                        del st.session_state[f"feedback_{ck_key}"]
                        st.rerun()

# ---------------- TAB 2: CHAPTER EXAM ----------------
with tab_exam:
    if not selected_book_id:
        st.info("Hãy chọn hoặc nạp một cuốn sách trước.")
    else:
        conn = get_conn()
        book = conn.execute("SELECT * FROM books WHERE id = ?", (selected_book_id,)).fetchone()
        ch_num = book["current_chapter"]
        ch = conn.execute(
            "SELECT * FROM chapters WHERE book_id = ? AND chapter_num = ?",
            (selected_book_id, ch_num),
        ).fetchone()
        chunks = conn.execute(
            "SELECT raw_text FROM chunks WHERE book_id = ? AND chapter_num = ? ORDER BY chunk_idx",
            (selected_book_id, ch_num),
        ).fetchall()
        conn.close()

        if not ch:
            st.success("Bạn đã vượt qua tất cả các chương của cuốn sách này!")
        else:
            st.subheader(f"Cổng kiểm soát Chương {ch_num}: {ch['title']}")
            st.caption("Điều kiện qua chương: **≥ 80/100** và **0 lỗi Khái niệm lõi**.")

            exam_key = f"exam_{selected_book_id}_{ch_num}_{ch['attempt_count'] + 1}"
            combined_text = "\n\n".join(r["raw_text"] for r in chunks)

            if exam_key not in st.session_state:
                if st.button(f"Bắt đầu Kiểm tra Chương {ch_num} (Lần {ch['attempt_count'] + 1})", type="primary", use_container_width=True):
                    with st.spinner("Đang sinh đề kiểm tra (Model Pro)..."):
                        st.session_state[exam_key] = engine.llm.generate_chapter_exam(
                            ch["title"], combined_text, ch["attempt_count"] + 1
                        )
                    st.rerun()
            else:
                exam = st.session_state[exam_key]
                with st.form(f"form_{exam_key}"):
                    st.markdown("#### 1. Trắc nghiệm vận dụng (40đ)")
                    mcq_picks = {}
                    for q in exam["mcqs"]:
                        tag = " `KHÁI NIỆM LÕI`" if q.get("is_core") else ""
                        opts = [f"{k}. {v}" for k, v in q["options"].items()]
                        p = st.radio(f"**Câu {q['id']}**{tag}: {q['question']}", opts, key=f"{exam_key}_q{q['id']}")
                        mcq_picks[q["id"]] = p.split(".")[0].strip().upper()

                    st.markdown("#### 2. Tình huống phản biện (40đ)")
                    st.write(exam["case_question"])
                    case_ans = st.text_area("Phân tích của bạn:", height=120, key=f"{exam_key}_case")

                    st.markdown("#### 3. Tự tóm tắt mạch logic (20đ)")
                    st.write(exam["summary_prompt"])
                    sum_ans = st.text_area("Tóm tắt 3 câu:", height=90, key=f"{exam_key}_sum")

                    submit_exam = st.form_submit_button("Nộp bài & Chấm Cổng 80%", type="primary", use_container_width=True)

                if submit_exam:
                    mcq_correct = 0
                    mcq_core_errors = 0
                    for q in exam["mcqs"]:
                        if mcq_picks[q["id"]] == q["answer"].upper():
                            mcq_correct += 1
                        elif q.get("is_core"):
                            mcq_core_errors += 1

                    with st.spinner("Đang chấm & xét điều kiện qua chương..."):
                        case_grade = engine.llm.grade_short_answer(
                            exam["case_question"], case_ans, combined_text, max_points=40
                        )
                        sum_grade = engine.llm.grade_short_answer(
                            exam["summary_prompt"], sum_ans, combined_text, max_points=20
                        )
                        gate = engine.apply_chapter_exam_outcome(
                            book_id=selected_book_id,
                            chapter_num=ch_num,
                            mcq_correct=mcq_correct,
                            mcq_total=len(exam["mcqs"]),
                            mcq_core_errors=mcq_core_errors,
                            case_grade=case_grade,
                            summary_grade=sum_grade,
                            new_mental_model=exam.get("new_mental_model"),
                        )

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Tổng điểm", f"{gate['total_score']}/100")
                    col2.metric("Lỗi Lõi", gate["core_errors"])
                    col3.metric("Kết quả", gate["decision"])

                    st.info(f"**Tình huống:** {case_grade['nhan_xet']}")
                    st.info(f"**Tóm tắt:** {sum_grade['nhan_xet']}")

                    if gate["decision"] == "PASS":
                        st.success("✅ ĐẠT! Đã mở khóa chương tiếp theo và lưu mô hình mới vào Mạng lưới Munger.")
                    elif gate["decision"] == "CONDITIONAL":
                        st.warning("⚠️ ĐẠT CÓ ĐIỀU KIỆN: Hãy ôn lại điểm hổng trước khi thi lại.")
                    else:
                        st.error("❌ CHƯA ĐẠT: Hệ thống đã hạ 1 tầng độ khó và đặt lại mảnh đọc.")

                    del st.session_state[exam_key]

# ---------------- TAB 3: INGEST BOOK & AI ROADMAP ----------------
with tab_ingest:
    st.subheader("🧭 AI Thiết kế Lộ trình & Chọn sách tối ưu")
    st.caption("AI tự đọc Hồ sơ năng lực, Mạng lưới Munger và Sổ lỗi của bạn trong Cloud DB để chọn 3 cuốn sách vừa tầm nhất.")

    profile_now = load_profile()
    custom_goal = st.text_input(
        "Mục tiêu hoặc chủ đề muốn ưu tiên thêm (để trống nếu giữ mục tiêu Munger hiện tại):",
        placeholder="VD: Muốn hiểu sâu hơn về xác suất, tâm lý đám đông hoặc kinh tế học...",
    )
    if st.button("✨ AI Phân tích năng lực & Đề xuất lộ trình mới", type="primary", use_container_width=True):
        conn = get_conn()
        mm_rows = [dict(r) for r in conn.execute("SELECT name, domain, mastery_level FROM mental_models").fetchall()]
        err_rows = [r["concept"] for r in conn.execute("SELECT concept FROM error_log WHERE resolved = 0 ORDER BY id DESC LIMIT 8").fetchall()]
        conn.close()
        with st.spinner("Đang phân tích năng lực & thiết kế lộ trình 3 cuốn sách..."):
            rec = engine.llm.recommend_reading_roadmap(profile_now, mm_rows, err_rows, custom_goal.strip())
        profile_now["ai_phan_tich"] = rec.get("phan_tich_nang_luc", "")
        profile_now["lo_trinh_sach"] = rec.get("lo_trinh", profile_now.get("lo_trinh_sach", []))
        profile_now["sach_mien_phi_kinh_dien"] = rec.get("sach_mien_phi_kinh_dien", "")
        save_profile(profile_now)
        st.success("Đã cập nhật lộ trình tối ưu vào Cloud DB!")
        st.rerun()

    if profile_now.get("ai_phan_tich"):
        st.info(f"**Đánh giá năng lực hiện tại:** {profile_now['ai_phan_tich']}")

    # Code Logic (0 token): Đối chiếu lộ trình AI với kho sách đã nạp để lọc sách chưa có PDF/EPUB
    conn = get_conn()
    existing_titles = [
        r["title"].strip().lower()
        for r in conn.execute("SELECT title FROM books").fetchall()
    ]
    conn.close()

    def _is_book_ingested(book_title: str) -> bool:
        key = book_title.strip().lower()[:18]
        return any(key in t or t in book_title.strip().lower() for t in existing_titles if t)

    roadmap = profile_now.get("lo_trinh_sach", [])
    missing_books = [b for b in roadmap if not _is_book_ingested(b.get("ten_sach", ""))]

    if missing_books:
        st.warning(
            f"📌 **Còn {len(missing_books)} cuốn trong lộ trình chưa có file PDF/EPUB:** "
            + ", ".join(f"**{b.get('ten_sach', '')}**" for b in missing_books)
        )

    pillars_list = [
        "tu_duy_he_thong_va_inversion",
        "tam_ly_hanh_vi_va_dong_co",
        "xac_suat_va_tu_duy_dinh_luong",
    ]

    if roadmap:
        for idx_b, b in enumerate(roadmap):
            b_title = b.get("ten_sach", "")
            b_author = b.get("tac_gia", "")
            b_pillar = b.get("tru_cot", pillars_list[0])
            already_in = _is_book_ingested(b_title)

            with st.container(border=True):
                status_badge = "✅ **Đã có trong kho**" if already_in else "⏳ **Chưa có PDF/EPUB — Cần tự tìm**"
                st.markdown(f"**#{b.get('thu_tu', idx_b + 1)} — {b_title}** *({b_author})* &nbsp;|&nbsp; {status_badge}")
                if b.get("do_kho"):
                    st.caption(f"Độ khó: {b['do_kho']} • Trụ cột: {b_pillar}")
                if b.get("ly_do_phu_hop"):
                    st.write(b["ly_do_phu_hop"])
                if not already_in:
                    search_hint = f'"{b_title}" "{b_author}" epub OR pdf'
                    st.caption(f"🔎 Gợi ý từ khóa tự tìm: `{search_hint}`")
                    if b.get("cach_tim_sach"):
                        st.caption(f"💡 {b['cach_tim_sach']}")
                    if st.button(f"📥 Chọn nạp file cho cuốn này", key=f"prefill_book_{idx_b}"):
                        st.session_state["prefill_title"] = b_title
                        st.session_state["prefill_author"] = b_author
                        st.session_state["prefill_pillar"] = b_pillar if b_pillar in pillars_list else pillars_list[0]
                        st.toast(f"Đã điền sẵn thông tin '{b_title}' ở khung tải file bên dưới!")
                        st.rerun()

    if profile_now.get("sach_mien_phi_kinh_dien"):
        st.caption(f"📚 {profile_now['sach_mien_phi_kinh_dien']}")

    st.divider()
    st.subheader("📥 Nạp file sách để bắt đầu học (EPUB / PDF / TXT)")
    uploaded = st.file_uploader("Chọn file sách từ iPhone hoặc Mac", type=["epub", "pdf", "txt"])
    title_in = st.text_input(
        "Tên sách",
        value=st.session_state.get("prefill_title", ""),
        placeholder="VD: The Great Mental Models, Vol. 1",
    )
    author_in = st.text_input(
        "Tác giả",
        value=st.session_state.get("prefill_author", ""),
        placeholder="VD: Shane Parrish",
    )
    default_pillar = st.session_state.get("prefill_pillar", pillars_list[0])
    pillar_idx = pillars_list.index(default_pillar) if default_pillar in pillars_list else 0
    pillar_in = st.selectbox("Trụ cột năng lực", pillars_list, index=pillar_idx)
    if st.button("Cắt sách & Lưu vào Cloud DB", type="primary", use_container_width=True, disabled=(uploaded is None)):
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = Path(tmp.name)
        with st.spinner("Đang phân tích cấu trúc & cắt mảnh 150-350 từ..."):
            res = ingest_book(
                tmp_path,
                title=title_in.strip() or Path(uploaded.name).stem,
                author=author_in.strip(),
                pillar=pillar_in,
                llm_client=engine.llm,
            )
        tmp_path.unlink(missing_ok=True)
        st.success(f"✅ Đã nạp thành công! ID={res['book_id']} | {res['chapters']} chương | {res['chunks']} mảnh.")
        time.sleep(0.6)
        st.rerun()

    st.divider()
    if st.button("Nạp sách mẫu 1 chạm (test ngay)", use_container_width=True):
        sample = ROOT_DIR / "chapter1_map_territory.txt"
        if sample.exists():
            res = ingest_book(
                sample,
                title="The Great Mental Models (Bản mẫu)",
                author="Shane Parrish",
                pillar="tu_duy_he_thong_va_inversion",
                llm_client=engine.llm,
            )
            st.success(f"Đã nạp sách mẫu (ID={res['book_id']}, {res['chunks']} mảnh)!")
            time.sleep(0.6)
            st.rerun()

# ---------------- TAB 4: PROFILE & MUNGER ----------------
with tab_profile:
    profile = load_profile()
    st.subheader("Hồ sơ năng lực")
    st.write(f"**Mục tiêu:** {profile.get('muc_tieu', '')}")

    pillars = profile.get("diem_tru_cot", {})
    if pillars:
        cols = st.columns(len(pillars))
        for col, (k, v) in zip(cols, pillars.items()):
            col.metric(k.replace("_", " ").title(), f"{v} / 5")

    conn = get_conn()
    models = conn.execute(
        "SELECT name, one_line_summary, mastery_level, source_book FROM mental_models ORDER BY id DESC"
    ).fetchall()
    errors = conn.execute(
        "SELECT chapter_num, concept, review_after_chapter FROM error_log WHERE resolved = 0 ORDER BY id DESC LIMIT 15"
    ).fetchall()
    glossary_rows = []
    if selected_book_id:
        glossary_rows = conn.execute(
            "SELECT term_en, term_vi FROM glossary WHERE book_id = ? ORDER BY term_en",
            (selected_book_id,),
        ).fetchall()
    conn.close()

    st.divider()
    st.subheader("🧠 Mạng lưới Mô hình Tư duy")
    for m in models:
        st.markdown(f"- **{m['name']}** *(Mức {m['mastery_level']}/5)*: {m['one_line_summary']}")

    st.subheader("🔁 Sổ lỗi chờ ôn ngắt quãng")
    if not errors:
        st.caption("Chưa có lỗi tồn đọng.")
    for e in errors:
        st.markdown(f"- Chương {e['chapter_num']}: **{e['concept']}** *(ôn từ Ch.{e['review_after_chapter']})*")

    st.subheader("📖 Từ điển thuật ngữ đã khóa")
    if not glossary_rows:
        st.caption("Thuật ngữ sẽ tự động lưu khi bạn đọc.")
    for g in glossary_rows:
        st.markdown(f"- `{g['term_en']}` → {g['term_vi']}")