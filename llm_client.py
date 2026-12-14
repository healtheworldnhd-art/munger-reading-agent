"""Lớp LLM (Phi logic): Ưu tiên Gemini 4 Neon (tự dự phòng sang Hydrogen) và ép đầu ra JSON gọn nhẹ."""

import json
import re
from typing import Any, Dict

from config import get_secret


class HybridLLMClient:
    def __init__(self, mock: bool = False, api_key: str = ""):
        resolved_key = api_key.strip() or get_secret("GEMINI_API_KEY")
        env_mock = get_secret("MOCK_LLM", "0") == "1"
        self.mock = mock or env_mock or (not resolved_key)
        # Ưu tiên gemini-4-neon theo yêu cầu (tự dự phòng sang gemini-4-hydrogen nếu key chưa bật gói trả phí)
        self.model_fast = get_secret("MODEL_FAST", "gemini-4-neon") or "gemini-4-neon"
        self.model_deep = get_secret("MODEL_DEEP", "gemini-4-neon") or "gemini-4-neon"
        self.client = None
        if not self.mock:
            from google import genai

            # Cả khóa AQ. (chuẩn mới của Google AI Studio) và khóa AIza đều kết nối trực tiếp
            self.client = genai.Client(api_key=resolved_key)

    def _discover_text_models(self):
        """Tự động dò các model tạo văn bản (Neon / Hydrogen / Flash) đang mở trên API key hiện tại."""
        found = []
        allow_tokens = ("neon", "hydrogen", "flash")
        skip_tokens = ("image", "audio", "embedding", "tts", "veo", "live", "aqa")
        try:
            for m in self.client.models.list():
                name = getattr(m, "name", "") or ""
                short = name.replace("models/", "")
                low = short.lower()
                if not any(tok in low for tok in allow_tokens):
                    continue
                if any(tok in low for tok in skip_tokens):
                    continue
                actions = getattr(m, "supported_actions", None) or []
                if actions and not any("generatecontent" in str(a).lower() for a in actions):
                    continue
                found.append(short)
        except Exception:
            pass
        found.sort(reverse=True)
        return found

    @staticmethod
    def _parse_json_text(raw_text: str) -> Dict[str, Any]:
        cleaned = (raw_text or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return json.loads(cleaned)

    def _call_json(self, model: str, prompt: str) -> Dict[str, Any]:
        from google.genai import types

        candidates = []
        for m in [
            model,
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
        ]:
            if m and m not in candidates:
                candidates.append(m)

        last_err = None
        tried = set()
        for m in candidates:
            tried.add(m)
            try:
                resp = self.client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.3,
                    ),
                )
                return self._parse_json_text(resp.text)
            except Exception as e:
                last_err = e
                continue

        # Dự phòng cuối: tự dò danh sách model đang mở trên key của người dùng
        for m in self._discover_text_models():
            if m in tried:
                continue
            try:
                resp = self.client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.3,
                    ),
                )
                return self._parse_json_text(resp.text)
            except Exception as e:
                last_err = e
                continue

        raise last_err

    def learn_pdf_cleaning_rules(self, sample_pages: str) -> Dict[str, str]:
        if self.mock:
            return {
                "chapter_regex": r"^(?:CHAPTER|Chapter|CHƯƠNG|Chương)\s+\d+.*$",
                "noise_regex": r"^\s*\d+\s*$",
            }
        prompt = f"""
Phân tích 5 trang mẫu của file PDF dưới đây và trả về JSON gồm 2 biểu thức regex Python:
- "chapter_regex": khớp dòng tiêu đề bắt đầu chương mới.
- "noise_regex": khớp dòng số trang hoặc header/footer lặp lại cần xóa.

MẪU PDF:
{sample_pages[:4000]}
"""
        try:
            return self._call_json(self.model_fast, prompt)
        except Exception:
            return {
                "chapter_regex": r"^(?:CHAPTER|Chapter|CHƯƠNG|Chương)\s+\d+.*$",
                "noise_regex": r"^\s*\d+\s*$",
            }

    def generate_pretest(
        self, chapter_title: str, chapter_preview: str, profile_tier: int
    ) -> Dict[str, Any]:
        if self.mock:
            return {
                "questions": [
                    {
                        "id": 1,
                        "question": f"[{chapter_title}] Vì sao 'bản đồ' luôn khác với 'lãnh thổ' thực tế?",
                        "options": {
                            "A": "Vì bản đồ luôn vẽ sai hoàn toàn",
                            "B": "Vì bản đồ buộc phải lược bỏ chi tiết để dễ dùng",
                            "C": "Vì lãnh thổ không bao giờ thay đổi",
                            "D": "Vì bản đồ lớn hơn lãnh thổ",
                        },
                        "answer": "B",
                        "concept": "Map vs Territory",
                    },
                    {
                        "id": 2,
                        "question": "Rủi ro lớn nhất khi tin tuyệt đối vào một mô hình/báo cáo tóm tắt là gì?",
                        "options": {
                            "A": "Mất nhiều thời gian đọc",
                            "B": "Bỏ sót những thay đổi mới hoặc chi tiết ngoại lệ ở thực địa",
                            "C": "Không thể chia sẻ cho người khác",
                            "D": "Tốn nhiều giấy in",
                        },
                        "answer": "B",
                        "concept": "Model Limitations",
                    },
                    {
                        "id": 3,
                        "question": "Khi nào một bản đồ cũ trở nên nguy hiểm nhất?",
                        "options": {
                            "A": "Khi thực tế đã thay đổi nhưng ta vẫn hành động theo bản đồ cũ",
                            "B": "Khi bản đồ có nhiều màu sắc",
                            "C": "Khi bản đồ được vẽ bởi chuyên gia",
                            "D": "Khi ta đối chiếu nó với thực tế",
                        },
                        "answer": "A",
                        "concept": "Updating Mental Models",
                    },
                    {
                        "id": 4,
                        "question": "Cách dùng bản đồ (mô hình tư duy) đúng chuẩn Charlie Munger là gì?",
                        "options": {
                            "A": "Chỉ dùng duy nhất 1 mô hình cho mọi vấn đề",
                            "B": "Bỏ hoàn toàn mô hình và chỉ làm theo cảm tính",
                            "C": "Dùng nhiều mô hình kết hợp và liên tục cập nhật theo thực tế",
                            "D": "Thuộc lòng định nghĩa mà không cần kiểm chứng",
                        },
                        "answer": "C",
                        "concept": "Latticework of Models",
                    },
                ]
            }

        prompt = f"""
Bạn là Huấn luyện viên Tự Đọc & Tư Duy theo phong cách Charlie Munger.
Hãy tạo đúng 4 câu trắc nghiệm Pre-test tiếng Việt để đo năng lực đầu vào cho chương: "{chapter_title}".
Tầng năng lực hiện tại của người đọc: Tầng {profile_tier} (1=Mới bắt đầu, 2=Cơ bản, 3=Nâng cao).
Trích đoạn đầu chương:
{chapter_preview[:1500]}

Trả về JSON theo cấu trúc:
{{
  "questions": [
    {{
      "id": 1,
      "question": "...",
      "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "answer": "A",
      "concept": "tên khái niệm ngắn"
    }}
  ]
}}
"""
        return self._call_json(self.model_fast, prompt)

    def process_reading_chunk(self, compact_ctx: Dict[str, Any]) -> Dict[str, Any]:
        if self.mock:
            return {
                "ban_dich": (
                    "[Bản dịch mẫu] Bản đồ (map) không phải là lãnh thổ (territory). "
                    "Bản đồ chỉ là một bản rút gọn của thực tế để giúp ta định hướng; "
                    "nếu bản đồ chi tiết 100% như thật thì nó sẽ to bằng cả lãnh thổ và trở nên vô dụng. "
                    "Vì vậy mọi mô hình, báo cáo hay chỉ số đều ẩn chứa những thứ bị lược bỏ."
                ),
                "kien_thuc_bo_tro": (
                    "Khái niệm này do nhà triết học Alfred Korzybski đặt ra (1931) và được Charlie Munger "
                    "dùng làm nền móng: đừng bao giờ nhầm bảng báo cáo tài chính (bản đồ) với sức khỏe thật của doanh nghiệp (lãnh thổ)."
                ),
                "tu_moi_can_luu": {
                    "Map": "Bản đồ / Mô hình rút gọn",
                    "Territory": "Lãnh thổ / Thực tế khách quan",
                },
                "cau_trac_nghiem": {
                    "question": "Tại sao một bản đồ hoàn hảo tỷ lệ 1:1 lại vô dụng?",
                    "options": {
                        "A": "Vì nó quá đắt để in",
                        "B": "Vì nó không còn khả năng tóm lược để hỗ trợ ra quyết định",
                        "C": "Vì nó không có màu",
                        "D": "Vì chỉ nhà địa lý mới đọc được",
                    },
                    "answer": "B",
                    "concept": "Abstraction Trade-off",
                },
                "cau_tra_loi_ngan": (
                    "Hãy nêu 1 ví dụ trong công việc hoặc cuộc sống của bạn mà 'bản đồ' (điểm số, KPI, lời tóm tắt) "
                    "khác xa 'lãnh thổ' (thực tế) — và liên hệ với mô hình Inversion (Tư duy ngược) bạn đã biết."
                ),
            }

        prompt = f"""
Bạn là Huấn luyện viên Tự Đọc & Tư Duy (Charlie Munger Latticework).
Dựa trên ngữ cảnh siêu gọn sau:
{json.dumps(compact_ctx, ensure_ascii=False)}

Hãy thực hiện:
1. Dịch "doan_van_goc" sang tiếng Việt tự nhiên, sát nghĩa học thuật, giữ thuật ngữ gốc trong ngoặc và tuân thủ "tu_dien_da_khoa".
2. Viết "kien_thuc_bo_tro" phù hợp với "tang_nang_luc" (Tầng 1: giải thích nền rất rõ bằng ví dụ đời thường; Tầng 2: chỉ bổ sung phần khó; Tầng 3: đào sâu sắc thái ẩn).
3. Trích xuất 1-3 thuật ngữ mới quan trọng vào "tu_moi_can_luu".
4. Tạo 1 câu trắc nghiệm cài bẫy hiểu nhầm + 1 câu trả lời ngắn (1-3 câu) yêu cầu diễn đạt lại bằng lời riêng hoặc liên kết với "mo_hinh_lien_quan".

Trả về JSON:
{{
  "ban_dich": "...",
  "kien_thuc_bo_tro": "...",
  "tu_moi_can_luu": {{"Term EN": "Nghĩa VI"}},
  "cau_trac_nghiem": {{
    "question": "...",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "answer": "A",
    "concept": "..."
  }},
  "cau_tra_loi_ngan": "..."
}}
"""
        return self._call_json(self.model_fast, prompt)

    def grade_short_answer(
        self, question: str, user_answer: str, chunk_text: str, max_points: int = 40
    ) -> Dict[str, Any]:
        if self.mock:
            words = len(user_answer.strip().split())
            if words < 4 or user_answer.strip().lower() in {"ko biết", "không biết", "chịu"}:
                return {
                    "score": 0,
                    "sai_khai_niem_loi": True,
                    "lo_hong_moi": ["Chưa tự diễn đạt được ví dụ thực tế cho Map vs Territory"],
                    "nhan_xet": "Bạn chưa đưa ra ví dụ cụ thể. Gợi ý: hãy nghĩ về 1 chỉ số KPI hoặc bảng điểm không phản ánh đúng năng lực thật.",
                }
            return {
                "score": int(max_points * 0.85),
                "sai_khai_niem_loi": False,
                "lo_hong_moi": [],
                "nhan_xet": "Ví dụ sát thực tế và đúng bản chất sự chênh lệch giữa mô hình rút gọn với thực địa.",
            }

        prompt = f"""
Chấm câu trả lời ngắn của người đọc (thang tối đa {max_points} điểm).
Không khen xã giao. Chỉ ra chính xác điểm đúng và lỗ hổng tư duy nếu có.

Câu hỏi: {question}
Đoạn sách gốc: {chunk_text[:1200]}
Câu trả lời của người đọc: {user_answer}

Trả về JSON:
{{
  "score": 0,
  "sai_khai_niem_loi": false,
  "lo_hong_moi": ["tên lỗ hổng nếu có"],
  "nhan_xet": "..."
}}
"""
        return self._call_json(self.model_deep, prompt)

    def generate_chapter_exam(
        self, chapter_title: str, chapter_summary_chunks: str, attempt_num: int
    ) -> Dict[str, Any]:
        if self.mock:
            return {
                "mcqs": [
                    {
                        "id": 1,
                        "question": f"[Đề lần {attempt_num}] Điều nào đúng nhất về bản chất của mọi mô hình tư duy?",
                        "options": {
                            "A": "Mô hình càng phức tạp càng đúng",
                            "B": "Mọi mô hình đều là sự rút gọn có chủ đích của thực tế",
                            "C": "Mô hình thay thế hoàn toàn cho quan sát thực tế",
                            "D": "Chỉ cần 1 mô hình duy nhất cho mọi ngành",
                        },
                        "answer": "B",
                        "is_core": True,
                        "concept": "Map vs Territory",
                    },
                    {
                        "id": 2,
                        "question": "Sai lầm chết người khi ra quyết định chỉ nhìn vào con số trung bình là gì?",
                        "options": {
                            "A": "Số trung bình che giấu độ phân tán và các rủi ro cực đoan",
                            "B": "Số trung bình khó tính toán",
                            "C": "Không ai hiểu số trung bình",
                            "D": "Không có sai lầm nào",
                        },
                        "answer": "A",
                        "is_core": False,
                        "concept": "Hidden Detail in Summaries",
                    },
                    {
                        "id": 3,
                        "question": "Khi thực địa thay đổi nhanh hơn bản đồ, hành động tối ưu là gì?",
                        "options": {
                            "A": "Ép thực tế phải giống bản đồ",
                            "B": "Cập nhật lại bản đồ dựa trên phản hồi thực tế",
                            "C": "Ngừng đo lường hoàn toàn",
                            "D": "Giữ nguyên kế hoạch cũ cho nhất quán",
                        },
                        "answer": "B",
                        "is_core": True,
                        "concept": "Updating Models",
                    },
                    {
                        "id": 4,
                        "question": "Tại sao người đọc sách tóm tắt dễ bị ảo tưởng năng lực hơn người tự đọc sách gốc?",
                        "options": {
                            "A": "Vì sách tóm tắt là 'bản đồ của bản đồ', lược bỏ bối cảnh và ngoại lệ",
                            "B": "Vì sách tóm tắt luôn dịch sai",
                            "C": "Vì sách gốc dài hơn nên tự động đúng",
                            "D": "Vì podcast nói quá nhanh",
                        },
                        "answer": "A",
                        "is_core": False,
                        "concept": "Map of a Map",
                    },
                ],
                "case_question": (
                    "Một doanh nghiệp đánh giá nhân viên hoàn toàn dựa trên số giờ online trên phần mềm chấm công. "
                    "Hãy dùng mô hình 'Bản đồ không phải lãnh thổ' kết hợp 'Thiên kiến động cơ' để phân tích hậu quả."
                ),
                "summary_prompt": "Tự tóm tắt mạch logic cốt lõi của cả chương trong đúng 3 câu bằng lời của bạn.",
                "new_mental_model": {
                    "name": "The Map is Not the Territory (Bản đồ không phải lãnh thổ)",
                    "domain": "tu_duy_he_thong_va_inversion",
                    "one_line_summary": "Mọi mô hình/chỉ số đều là bản rút gọn của thực tế; luôn đối chiếu thực địa và cập nhật khi bối cảnh đổi.",
                    "keywords": "map,territory,ban do,lanh tho,mo hinh,kpi,summary",
                },
            }

        prompt = f"""
Tạo bài kiểm tra tổng cuối chương "{chapter_title}" (Lần thi thứ {attempt_num} — nếu lần >= 2 phải đổi hoàn toàn tình huống câu hỏi).
Nội dung trọng tâm chương:
{chapter_summary_chunks[:3000]}

Gồm:
- 4 câu trắc nghiệm vận dụng (đánh dấu "is_core": true cho 2 câu khái niệm lõi).
- 1 câu tình huống phản biện ngắn ("case_question").
- 1 yêu cầu tự tóm tắt mạch logic ("summary_prompt").
- 1 mô hình tư duy mới rút ra từ chương ("new_mental_model") để lưu vào Mạng lưới Munger.

Trả về JSON đúng cấu trúc:
{{
  "mcqs": [{{"id": 1, "question": "...", "options": {{"A":"...","B":"...","C":"...","D":"..."}}, "answer": "A", "is_core": true, "concept": "..."}}],
  "case_question": "...",
  "summary_prompt": "...",
  "new_mental_model": {{"name": "...", "domain": "...", "one_line_summary": "...", "keywords": "kw1,kw2"}}
}}
"""
        return self._call_json(self.model_deep, prompt)

    def recommend_reading_roadmap(
        self,
        profile: Dict[str, Any],
        mental_models: list,
        recent_errors: list,
        custom_goal: str = "",
    ) -> Dict[str, Any]:
        """Gọi MODEL_DEEP phân tích năng lực hiện tại và thiết kế lộ trình 3 cuốn sách tối ưu."""
        if self.mock:
            return {
                "phan_tich_nang_luc": (
                    "Bạn đang ở Tầng 1, có nền quan sát tốt nhưng cần bù gấp hai trụ cột "
                    "Tâm lý động cơ và Xác suất ứng dụng trước khi đọc sách học thuật nặng."
                ),
                "lo_trinh": [
                    {
                        "thu_tu": 1,
                        "ten_sach": "The Great Mental Models, Vol. 1: General Thinking Concepts",
                        "tac_gia": "Shane Parrish",
                        "tru_cot": "tu_duy_he_thong_va_inversion",
                        "do_kho": "2/5 (Vừa tầm)",
                        "ly_do_phu_hop": "Xây khung xương 9 mô hình tư duy gốc với ngôn ngữ sáng rõ, dễ chuyển từ nghe podcast sang tự đọc sâu.",
                        "cach_tim_sach": "Tìm bản EPUB/Kindle trên fs.blog hoặc Amazon/Google Books.",
                    },
                    {
                        "thu_tu": 2,
                        "ten_sach": "Influence: The Psychology of Persuasion",
                        "tac_gia": "Robert Cialdini",
                        "tru_cot": "tam_ly_hanh_vi_va_dong_co",
                        "do_kho": "3/5 (Tăng nhẹ)",
                        "ly_do_phu_hop": "Cuốn sách Charlie Munger đánh giá cao nhất để vá lỗ hổng về thiên kiến động cơ và tâm lý hành vi.",
                        "cach_tim_sach": "Tìm bản EPUB/PDF chính thức (bản Revised and Expanded).",
                    },
                    {
                        "thu_tu": 3,
                        "ten_sach": "Thinking in Bets",
                        "tac_gia": "Annie Duke",
                        "tru_cot": "xac_suat_va_tu_duy_dinh_luong",
                        "do_kho": "3/5 (Tăng nhẹ)",
                        "ly_do_phu_hop": "Nhập môn tư duy xác suất và tỷ lệ nền (Base Rate) qua tình huống thực tế, không ngập công thức toán.",
                        "cach_tim_sach": "Tìm bản EPUB trên Google Books / Kindle.",
                    },
                ],
                "sach_mien_phi_kinh_dien": "Gợi ý đọc thêm miễn phí (Public Domain trên standardebooks.org): Meditations (Marcus Aurelius) hoặc Poor Richard's Almanack.",
            }

        prompt = f"""
Bạn là Cố vấn Lộ trình Tự Đọc theo triết lý Charlie Munger (Vùng phát triển gần: chọn sách khó hơn năng lực hiện tại 15-20%).
Hồ sơ năng lực hiện tại:
{json.dumps(profile, ensure_ascii=False)}

Mô hình tư duy đã có ({len(mental_models)}):
{json.dumps(mental_models[:10], ensure_ascii=False)}

Lỗ hổng tư duy gần đây:
{json.dumps(recent_errors[:8], ensure_ascii=False)}

Yêu cầu/Chủ đề ưu tiên mới của người đọc (nếu có): "{custom_goal}"

Hãy thiết kế lộ trình 3 cuốn sách tối ưu nhất (xếp theo bậc thang tăng dần), ưu tiên bản gốc tiếng Anh chất lượng cao và nêu rõ nơi tìm mua/tải hợp pháp (kèm 1 gợi ý sách kinh điển miễn phí trên Standard Ebooks / Project Gutenberg nếu phù hợp).

Trả về JSON đúng cấu trúc:
{{
  "phan_tich_nang_luc": "2-3 câu phân tích điểm mạnh và lỗ hổng cần vá lúc này",
  "lo_trinh": [
    {{
      "thu_tu": 1,
      "ten_sach": "...",
      "tac_gia": "...",
      "tru_cot": "tu_duy_he_thong_va_inversion",
      "do_kho": "2/5",
      "ly_do_phu_hop": "...",
      "cach_tim_sach": "..."
    }}
  ],
  "sach_mien_phi_kinh_dien": "..."
}}
"""
        return self._call_json(self.model_deep, prompt)
