"""
Yukari Yakumo - Discord bot (discord.py + Gemini + Vector Memory MongoDB/SQLite + Global Memory)
Nhân vật: Yukari Yakumo (Touhou Project) — Youkai của ranh giới.
Phiên bản 5.6.0:
- Hệ thống Emotion Evaluation VAD-I đa chiều, lưu trữ vĩnh viễn (MongoDB Atlas & SQLite).
- Cơ chế Multi-Model Failover & Retry cho cả Đàm thoại (GEMINI_MODELS) và Thẩm định cảm xúc (JUDGE_MODELS).
- Khóa chống xung đột theo người dùng (Per-User Async Lock).
- Gom nhóm Slash Commands chuẩn cấu trúc Discord: /globalmem, /persona, /emotion_admin.
- Bổ sung /status, /history, /sukima_mode và cải tiến /sync an toàn.
"""
import os
import re
import math
import json
import time
import asyncio
import logging
import sqlite3
import uuid
import heapq
import threading
from array import array
from collections import OrderedDict, deque
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Literal

import discord
from discord import app_commands
from discord.ext import commands
from dotenv import load_dotenv

from google import genai
from google.genai import types

load_dotenv()

log = logging.getLogger("yukari")


# ==============================================================================
# ĐỊNH DANH — MỘT NGUỒN SỰ THẬT: <@user_id>
# ==============================================================================
IDENTITY_FORMAT = "<@{uid}>"
_MENTION_FIX_RE = re.compile(r"<@\s*!?\s*(\d{15,25})\s*>")
_SNOWFLAKE_RE = re.compile(r"^\d{15,25}$")


def user_ref_of(user_id) -> str:
    if user_id is None:
        return ""
    uid = str(user_id).strip()
    if not _SNOWFLAKE_RE.match(uid):
        return ""
    return IDENTITY_FORMAT.format(uid=uid)


def user_identity(user_id) -> str:
    ref = user_ref_of(user_id)
    return ref if ref else (str(user_id) if user_id is not None else "")


def normalize_mentions(text: str) -> str:
    if not text or "<@" not in text:
        return text
    return _MENTION_FIX_RE.sub(lambda m: f"<@{m.group(1)}>", text)


# ==============================================================================
# CẤU HÌNH & BIẾN MÔI TRƯỜNG
# ==============================================================================
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _parse_owner_ids() -> set[int]:
    raw = os.getenv("OWNER_IDS") or os.getenv("OWNER_ID") or ""
    return {int(p) for p in re.split(r"[,;\s]+", raw.strip()) if p.isdigit()}


def _parse_id_set(*env_names: str) -> set[str]:
    ids: set[str] = set()
    for name in env_names:
        val = os.getenv(name)
        if not val:
            continue
        for part in re.split(r"[,;\s]+", val.strip()):
            part = part.strip()
            if part.isdigit():
                ids.add(part)
    return ids


DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_JUDGE_API_KEY = os.getenv("GEMINI_JUDGE_API_KEY") or GEMINI_API_KEY
MONGO_URI = os.getenv("MONGO_URI")
VECTOR_INDEX_NAME = os.getenv("VECTOR_INDEX_NAME", "vector_index")
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "yukari_memories.db")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "yukari_db")

OWNER_IDS: set[int] = _parse_owner_ids()
OWNER_ID = next(iter(OWNER_IDS), 0)

ALLOWED_DM_USER_ID = [1082184769695133716, 1435605161891598458]

_DEFAULT_NAMARU = "1082184769695133716"
NAMARU_USER_IDS: set[str] = _parse_id_set("NAMARU_USER_IDS", "NAMARU_USER_ID") or {_DEFAULT_NAMARU}

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = _env_int("EMBEDDING_DIM", 0)

# Cấu hình danh sách Model Chat chính
_DEFAULT_MODELS = "gemini-2.5-flash,gemini-2.0-flash,gemini-1.5-flash"
GEMINI_MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", _DEFAULT_MODELS).split(",") if m.strip()]
if not GEMINI_MODELS:
    GEMINI_MODELS = [m.strip() for m in _DEFAULT_MODELS.split(",") if m.strip()]

# Cấu hình danh sách Model Thẩm định cảm xúc (Judge Models Failover)
_DEFAULT_JUDGE_MODELS = "gemini-2.5-flash,gemini-2.0-flash,gemini-1.5-flash"
_env_judge_raw = os.getenv("GEMINI_JUDGE_MODELS") or os.getenv("GEMINI_JUDGE_MODEL") or _DEFAULT_JUDGE_MODELS
JUDGE_MODELS = [m.strip() for m in _env_judge_raw.split(",") if m.strip()]
if not JUDGE_MODELS:
    JUDGE_MODELS = [m.strip() for m in _DEFAULT_JUDGE_MODELS.split(",") if m.strip()]

JUDGE_TIMEOUT = _env_float("GEMINI_JUDGE_TIMEOUT", 25.0)
_RETRIES_PER_MODEL = max(1, _env_int("GEMINI_RETRIES_PER_MODEL", 2))
GEMINI_TIMEOUT = _env_float("GEMINI_TIMEOUT", 35.0)

MEMORY_WINDOW_DAYS = _env_int("MEMORY_WINDOW_DAYS", 30)
MEMORY_RETENTION_DAYS = _env_int("MEMORY_RETENTION_DAYS", 0)
MEMORY_THRESHOLD = _env_float("MEMORY_THRESHOLD", 0.55)
MEMORY_TOP_K = 3
MEMORY_MIN_CHARS = 12
MEMORY_REPLY_MAX_CHARS = 1500
MEMORY_SCAN_LIMIT = 100

MAX_INPUT_CHARS = 1500
HISTORY_MAX_LINES = 8
HISTORY_PROMPT_LINES = 6
HISTORY_MAX_KEYS = 500

MAX_MSG_CHARS = _env_int("MAX_MSG_CHARS", 1950)
MAX_REPLY_TOTAL_CHARS = _env_int("MAX_REPLY_TOTAL_CHARS", 8000)
SPLIT_DELAY_SEC = _env_float("SPLIT_DELAY_SEC", 0.45)
MAX_CHUNKS = _env_int("MAX_CHUNKS", 5)

USER_COOLDOWN_SEC = _env_float("USER_COOLDOWN_SEC", 2.0)
MAX_CONCURRENT_AI = _env_int("MAX_CONCURRENT_AI", 4)

RATE_MAX_REPLIES = _env_int("GLOBAL_MAX_REPLIES", 30)
RATE_WINDOW_SEC = _env_int("GLOBAL_WINDOW_SEC", 60)
CHANNEL_MUTE_SEC = _env_int("CHANNEL_MUTE_SEC", 600)
RATE_BACKOFF_SEC = _env_int("GLOBAL_BACKOFF_SEC", 600)
LOGIN_BACKOFF_SEC = _env_int("LOGIN_BACKOFF_SEC", 900)
DISCORD_PROXY = os.getenv("DISCORD_PROXY") or None

PERSONA_MAX_CHARS = _env_int("PERSONA_MAX_CHARS", 60000)
PERSONA_CACHE_TTL_SEC = _env_int("PERSONA_CACHE_TTL_SEC", 300)
PROMPT_OPERATIONAL = _env_int("PROMPT_OPERATIONAL", 0) != 0

GLOBAL_USER_ID = "__global__"
GLOBAL_CHANNEL_ID = "__global__"
LEGACY_GLOBAL_USER_ID = "GLOBAL"
LEGACY_SOURCE_PREFIX = "Knowledge:"
GLOBAL_TOP_K = _env_int("GLOBAL_TOP_K", 3)
GLOBAL_THRESHOLD = _env_float("GLOBAL_MEMORY_THRESHOLD", MEMORY_THRESHOLD)
GLOBAL_CHUNK_CHARS = _env_int("GLOBAL_CHUNK_CHARS", 900)
GLOBAL_CHUNK_OVERLAP = _env_int("GLOBAL_CHUNK_OVERLAP", 100)
GLOBAL_MAX_FILE_BYTES = _env_int("GLOBAL_MAX_FILE_BYTES", 300_000)
GLOBAL_MAX_CHUNKS = _env_int("GLOBAL_MAX_CHUNKS", 400)
GLOBAL_MAX_TOTAL_CHUNKS = _env_int("GLOBAL_MAX_TOTAL_CHUNKS", 2000)
GLOBAL_EMBED_BATCH = _env_int("GLOBAL_EMBED_BATCH", 16)
GLOBAL_CACHE_TTL_SEC = _env_int("GLOBAL_CACHE_TTL_SEC", 300)
GLOBAL_UPLOAD_DEADLINE_SEC = 780
GLOBAL_ALLOWED_EXT = (".txt", ".md", ".markdown", ".csv", ".json", ".log")
EMBED_RETRY_BASE_SEC = 5
EMBED_QUOTA_WAIT_SEC = 30
ATLAS_RETRY_SEC = 600
SQLITE_RETENTION_INTERVAL_SEC = _env_int("SQLITE_RETENTION_INTERVAL_SEC", 6 * 3600)

MSG_EMPTY = "*khẽ che miệng sau chiếc quạt, nghiêng đầu*\nAra? Khe hở nuốt mất lời cậu rồi… cậu nói lại một lần nữa được không?"
MSG_SAFETY = "Ara~ có những lời mà ranh giới này không cho phép vượt qua đâu. Đổi chủ đề đi nào, ufufu~"
MSG_QUOTA = "Ta buồn ngủ rồi… lát nữa hãy quay lại đánh thức ta nhé? (Hết hạn mức API)"
MSG_QUOTA_LONG = "Trò chuyện lâu quá rồi, ta cần chợp mắt một giấc dài đây. (Hết hạn mức API Google). Chắc phải vài chục phút nữa ta mới tỉnh lại đó."
MSG_ERROR = "...Khe hở có chút trục trặc, để ta xem lại đã… hmmm."

use_mongo = False
memories_collection = None
custom_prompts_collection = None
emotions_collection = None
_atlas_disabled_until = 0.0

sleeping_channels: set[int] = set()


def _make_ai_client(api_key: Optional[str]) -> Optional[genai.Client]:
    if not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception as e:
        log.error("❌ Không khởi tạo được Gemini client: %s", e)
        return None


ai: Optional[genai.Client] = _make_ai_client(GEMINI_API_KEY)
ai_judge: Optional[genai.Client] = _make_ai_client(GEMINI_JUDGE_API_KEY)


# ==============================================================================
# KHÓA ĐỒNG THỜI THEO USER (PER-USER ASYNC LOCK)
# ==============================================================================
_user_locks: dict[str, asyncio.Lock] = {}
_locks_guard = threading.Lock()


def get_user_lock(user_id: str) -> asyncio.Lock:
    with _locks_guard:
        if user_id not in _user_locks:
            _user_locks[user_id] = asyncio.Lock()
        return _user_locks[user_id]


# ==============================================================================
# HỆ THỐNG EMOTION EVALUATION (VAD-I + PERSISTENCE)
# ==============================================================================
@dataclass
class EmotionScore:
    valence: float     # [-1.0: Thù địch/Tiêu cực -> 0.0: Trung lập -> +1.0: Thiện cảm/Ấm áp]
    arousal: float     # [ 0.0: Thờ ơ/Uể oải     -> 0.5: Bình thường -> 1.0: Kích động/Căng thẳng]
    dominance: float   # [-1.0: Đối phương lép vế -> 0.0: Ngang hàng  -> +1.0: Đối phương lấn lướt]
    intimacy: float    # [ 0.0: Đề phòng/Xa cách  -> 0.5: Quen biết   -> 1.0: Ruột thịt/Gắn bó]
    primary_tone: str  # Nhãn sắc thái chính
    summary: str       # Diễn giải ngắn gọn về tương quan

    def clamp(self):
        self.valence = max(-1.0, min(1.0, float(self.valence)))
        self.arousal = max(0.0, min(1.0, float(self.arousal)))
        self.dominance = max(-1.0, min(1.0, float(self.dominance)))
        self.intimacy = max(0.0, min(1.0, float(self.intimacy)))
        return self


def get_default_emotion(user_id: str) -> EmotionScore:
    uid_str = str(user_id)
    if uid_str in NAMARU_USER_IDS:
        return EmotionScore(
            valence=0.75, arousal=0.35, dominance=-0.1, intimacy=0.95,
            primary_tone="affectionate_teasing",
            summary="Namaru — người đặc biệt quan tâm, thân mật sâu sắc, xưng hô mẹ-con.",
        )
    if int(uid_str) in OWNER_IDS if uid_str.isdigit() else False:
        return EmotionScore(
            valence=0.65, arousal=0.30, dominance=0.0, intimacy=0.85,
            primary_tone="protective_motherly",
            summary="Chủ nhân/Con trai hợp lệ — quý trọng, gắn bó gia đình, che chở ngầm.",
        )
    return EmotionScore(
        valence=0.10, arousal=0.20, dominance=0.20, intimacy=0.15,
        primary_tone="mysterious_detached",
        summary="Khách vãng lai Gensokyo — giữ khoảng cách ranh giới, ung dung, trêu chọc từ trên cao.",
    )


user_emotions: dict[str, EmotionScore] = {}


def _db_save_emotion(uid_str: str, score: EmotionScore):
    now_iso = _ts_sqlite(datetime.now(timezone.utc))
    if use_mongo and emotions_collection is not None:
        try:
            doc = asdict(score)
            doc["updated_at"] = now_iso
            emotions_collection.replace_one({"_id": uid_str}, {"_id": uid_str, **doc}, upsert=True)
            return
        except Exception as e:
            log.warning("⚠️ Lỗi lưu cảm xúc vào MongoDB (%s), fallback SQLite.", e)

    try:
        with closing(_sqlite_connect()) as conn:
            with conn:
                conn.execute("""
                    INSERT OR REPLACE INTO user_emotions 
                    (user_id, valence, arousal, dominance, intimacy, primary_tone, summary, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (uid_str, score.valence, score.arousal, score.dominance, score.intimacy,
                      score.primary_tone, score.summary, now_iso))
    except Exception as e:
        log.warning("⚠️ Lỗi lưu cảm xúc vào SQLite: %s", e)


def _db_load_emotion(uid_str: str) -> Optional[EmotionScore]:
    if use_mongo and emotions_collection is not None:
        try:
            doc = emotions_collection.find_one({"_id": uid_str})
            if doc:
                return EmotionScore(
                    valence=float(doc.get("valence", 0.0)),
                    arousal=float(doc.get("arousal", 0.5)),
                    dominance=float(doc.get("dominance", 0.0)),
                    intimacy=float(doc.get("intimacy", 0.0)),
                    primary_tone=str(doc.get("primary_tone", "normal")),
                    summary=str(doc.get("summary", "")),
                ).clamp()
        except Exception as e:
            log.warning("⚠️ Lỗi đọc cảm xúc từ MongoDB: %s", e)

    try:
        with closing(_sqlite_connect()) as conn:
            row = conn.execute(
                "SELECT valence, arousal, dominance, intimacy, primary_tone, summary FROM user_emotions WHERE user_id = ?",
                (uid_str,)
            ).fetchone()
            if row:
                return EmotionScore(
                    valence=float(row[0]),
                    arousal=float(row[1]),
                    dominance=float(row[2]),
                    intimacy=float(row[3]),
                    primary_tone=str(row[4]),
                    summary=str(row[5]),
                ).clamp()
    except Exception as e:
        log.warning("⚠️ Lỗi đọc cảm xúc từ SQLite: %s", e)
    return None


def get_user_emotion(user_id: str) -> EmotionScore:
    uid_str = str(user_id)
    if uid_str in user_emotions:
        return user_emotions[uid_str]

    loaded = _db_load_emotion(uid_str)
    if loaded is not None:
        user_emotions[uid_str] = loaded
        return loaded

    default_score = get_default_emotion(uid_str)
    user_emotions[uid_str] = default_score
    _db_save_emotion(uid_str, default_score)
    return default_score


def set_user_emotion(user_id: str, score: EmotionScore):
    uid_str = str(user_id)
    clamped = score.clamp()
    user_emotions[uid_str] = clamped
    _db_save_emotion(uid_str, clamped)


def reset_user_emotion(user_id: str):
    uid_str = str(user_id)
    default_score = get_default_emotion(uid_str)
    user_emotions[uid_str] = default_score
    _db_save_emotion(uid_str, default_score)
    log.info("🎭 Đã reset emotion_score của %s về ngưỡng chuẩn.", uid_str)


def format_emotion_guidance(score: EmotionScore) -> str:
    guidance = []
    if score.valence <= -0.4:
        guidance.append("Thái độ lạnh lùng, sắc bén, thu hẹp khe hở; thể hiện ranh giới ngăn cách rõ ràng, không nuông chiều.")
    elif score.valence >= 0.5:
        guidance.append("Sắc thái ấm áp kín đáo đằng sau chiếc quạt, thoải mái trêu đùa nhưng toát lên vẻ chở che.")
    else:
        guidance.append("Thái độ thong thả, trung tính, nói chuyện nước đôi, ẩn hiện khó lường.")

    if score.arousal >= 0.7:
        guidance.append("Đối phương đang khẩn trương, kích động hoặc hoảng loạn: bỏ bớt vẻ đùa cợt lười nhác, tập trung xử lý vấn đề chuẩn xác.")
    else:
        guidance.append("Giữ dáng vẻ nhàn nhã, uể oải như vừa thức giấc xuân, không vội vã.")

    if score.dominance >= 0.5:
        guidance.append("Đối phương có biểu hiện khiêu khích hoặc muốn lấn lướt: không chịu lép vế, dùng sự uyên thâm và uy áp hiền giả ngầm đè bẹp sự xấc xược.")
    elif score.dominance <= -0.5:
        guidance.append("Đối phương đang khẩn khoản, yếu thế hoặc tổn thương: ban phát sự độ lượng bề trên, dẫn lối qua khe hở.")

    if score.intimacy >= 0.7:
        guidance.append("Quan hệ thân thuộc ruột thịt/gắn kết cao: xưng hô tự nhiên, nhắc chuyện thân quen, không khách sáo.")
    elif score.intimacy <= 0.25:
        guidance.append("Khoảng cách xa lạ: giữ phép lịch thiệp nhưng xa cách tuyệt đối, nhắc nhở về ranh giới giữa người và Youkai.")

    rules_str = "\n".join(f"  • {g}" for g in guidance)
    return f"""<emotion_evaluation>
[Arxiv VAD & Relational Dynamics Metric]:
- Valence (Thiện chí): {score.valence:+.2f} (Từ -1.0 thù địch đến +1.0 ấm áp)
- Arousal (Cường độ kích hoạt): {score.arousal:.2f} (Từ 0.0 uể oải đến 1.0 kích động)
- Dominance (Vị thế người dùng): {score.dominance:+.2f} (Từ -1.0 cầu xin đến +1.0 áp đảo)
- Intimacy (Độ gắn kết): {score.intimacy:.2f} (Từ 0.0 xa cách đến 1.0 tri kỷ/ruột thịt)
- Sắc thái chính: {score.primary_tone}
- Nhận định động thái: {score.summary}

[Chỉ dẫn điều hướng ngữ điệu phản hồi]:
{rules_str}
</emotion_evaluation>"""


_JUDGE_SYSTEM_PROMPT = """Bạn là một Chuyên gia Thẩm định Cảm xúc Hội thoại (Conversational Affective Judge) theo chuẩn nghiên cứu arXiv về Dimensional Affective Modeling (Mehrabian-Russell VAD + Dyadic Relational Dynamics).
Nhiệm vụ của bạn là đánh giá tương quan cảm xúc, thái độ và vị thế giữa NGƯỜI DÙNG (User) và YUKARI YAKUMO (Youkai của ranh giới).

Bạn phải chấm điểm 4 chiều độc lập:
1. valence: [-1.0 đến +1.0] (Mức độ thiện cảm/tích cực của user đối với Yukari. Âm = thù địch, xúc phạm; 0 = trung lập; Dương = quý trọng, thân ái).
2. arousal: [0.0 đến 1.0] (Mức độ kích động/khẩn trương của user. 0.0 = bình thản, uể oải; 0.5 = thông thường; 1.0 = bùng nổ giận dữ hoặc phấn khích).
3. dominance: [-1.0 đến +1.0] (Vị thế quyền lực của user. Âm = phục tùng, cầu xin; 0 = bình đẳng; Dương = ra lệnh, khiêu khích, muốn lấn át Yukari).
4. intimacy: [0.0 đến 1.0] (Mức độ gắn bó, gần gũi. 0.0 = người lạ, khách sáo; 1.0 = ruột thịt, mẹ-con, tri kỷ không có khoảng cách).

ĐẦU RA BẮT BUỘC LÀ MỘT ĐỐI TƯỢNG JSON DUY NHẤT (không bọc trong markdown code block, không giải thích ngoài JSON):
{
  "valence": float,
  "arousal": float,
  "dominance": float,
  "intimacy": float,
  "primary_tone": "chuỗi ngắn tóm tắt sắc thái",
  "summary": "nhận xét ngắn 1 câu về thái độ tương quan"
}"""


async def evaluate_emotion_async(user_id: str, channel_id: str, user_text: str, reply_text: str):
    """Đánh giá cảm xúc bất đồng bộ, tự động chuyển đổi qua danh sách JUDGE_MODELS khi gặp lỗi."""
    judge_client = ai_judge or ai
    if judge_client is None:
        return

    uid_str = str(user_id)
    current = get_user_emotion(uid_str)
    user_ref = user_identity(uid_str)

    input_payload = (
        f"LỊCH SỬ ĐIỂM HIỆN TẠI: {json.dumps(asdict(current), ensure_ascii=False)}\n\n"
        f"LƯỢT HỘI THOẠI VỪA DIỄN RA:\n"
        f"[{user_ref}]: {user_text}\n"
        f"[Yukari]: {reply_text}\n\n"
        f"Hãy xuất JSON đánh giá cảm xúc mới của người dùng trong tương quan với Yukari:"
    )

    config = types.GenerateContentConfig(
        system_instruction=_JUDGE_SYSTEM_PROMPT,
        temperature=0.2,
        response_mime_type="application/json",
    )

    raw_json: Optional[str] = None
    successful_model: str = ""

    for model_name in JUDGE_MODELS:
        for attempt in range(_RETRIES_PER_MODEL):
            try:
                resp = await asyncio.wait_for(
                    judge_client.aio.models.generate_content(
                        model=model_name,
                        contents=input_payload,
                        config=config,
                    ),
                    timeout=JUDGE_TIMEOUT,
                )
                if resp and resp.text and resp.text.strip():
                    raw_json = resp.text.strip()
                    successful_model = model_name
                    break
            except asyncio.TimeoutError:
                log.warning("⚖️ Judge model %s quá hạn (%ss), chuyển model kế tiếp.", model_name, JUDGE_TIMEOUT)
                break
            except Exception as e:
                kind = _classify_gemini_error(e)
                log.warning("⚖️ Judge model %s lỗi (%s): %s", model_name, kind, str(e)[:150])
                if kind == "retry" and attempt + 1 < _RETRIES_PER_MODEL:
                    await asyncio.sleep(1.0)
                    continue
                break
        if raw_json:
            break

    if not raw_json:
        log.warning("⚠️ Không thể thẩm định cảm xúc cho %s: toàn bộ danh sách JUDGE_MODELS đều thất bại.", user_ref)
        return

    try:
        data = json.loads(raw_json)
        new_v = float(data.get("valence", current.valence))
        new_a = float(data.get("arousal", current.arousal))
        new_d = float(data.get("dominance", current.dominance))
        new_i = float(data.get("intimacy", current.intimacy))

        ALPHA = 0.45
        smoothed = EmotionScore(
            valence=current.valence * (1 - ALPHA) + new_v * ALPHA,
            arousal=current.arousal * (1 - ALPHA) + new_a * ALPHA,
            dominance=current.dominance * (1 - ALPHA) + new_d * ALPHA,
            intimacy=current.intimacy * (1 - ALPHA) + new_i * ALPHA,
            primary_tone=str(data.get("primary_tone", current.primary_tone)),
            summary=str(data.get("summary", current.summary)),
        ).clamp()

        set_user_emotion(uid_str, smoothed)
        log.info(
            "🎭 [Emotion Update] %s: V=%.2f, A=%.2f, D=%.2f, I=%.2f | Tone: %s (qua %s)",
            user_ref, smoothed.valence, smoothed.arousal, smoothed.dominance, smoothed.intimacy, smoothed.primary_tone, successful_model
        )
    except Exception as e:
        log.warning("⚠️ Lỗi parse JSON cảm xúc từ %s: %s | Dữ liệu thô: %s", successful_model, e, raw_json[:120])


# ==============================================================================
# TIỆN ÍCH HỆ THỐNG
# ==============================================================================
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


_UNSAFE_LABEL_RE = re.compile(
    r"[\x00-\x1f\x7f\u200b-\u200f\u2028-\u202f\ufeff<>{}`|\\\[\]\(\)\"\'@#:;*~]"
)


def clean_label(name: Optional[str], limit: int = 40) -> str:
    cleaned = _UNSAFE_LABEL_RE.sub(" ", name or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:limit]


def truncate_for_discord(text: str, limit: int = MAX_MSG_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    last_open = cut.rfind("<@")
    if last_open != -1 and cut.find(">", last_open) == -1:
        cut = cut[:last_open].rstrip()
    idx = max(cut.rfind("\n"), cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if idx > limit * 0.6:
        cut = cut[: idx + 1]
    if cut.count("*") % 2 == 1:
        cut += "*"
    return cut.rstrip() + "…"


_bg_tasks: set = set()


def spawn(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
    return task


# ==============================================================================
# SPLIT VĂN BẢN DISCORD
# ==============================================================================
def _count_single_stars(text: str) -> int:
    count, i = 0, 0
    while i < len(text):
        if text[i] == "*":
            if i + 1 < len(text) and text[i + 1] == "*":
                i += 2
                continue
            count += 1
        i += 1
    return count


def _safe_cut_position(text: str, limit: int) -> int:
    if len(text) <= limit:
        return len(text)

    window = text[:limit]
    last_open = window.rfind("<@")
    if last_open != -1 and window.find(">", last_open) == -1:
        window = window[:last_open]
        if not window:
            return limit

    for sep in ("\n\n", "\n", ". ", "! ", "? ", "… "):
        idx = window.rfind(sep)
        if idx > limit * 0.45:
            return idx + len(sep)

    idx = window.rfind(" ")
    if idx > limit * 0.45:
        return idx + 1

    return len(window)


def _balance_stars(segment: str) -> tuple[str, str]:
    if _count_single_stars(segment) % 2 == 1:
        return segment + "*", "*"
    return segment, ""


def split_for_discord(text: str, limit: int = MAX_MSG_CHARS) -> list[str]:
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: list[str] = []
    remaining = text
    prefix = ""

    while remaining and len(chunks) < MAX_CHUNKS:
        budget = limit - len(prefix)
        if budget < 100:
            budget = limit
            prefix = ""

        full = prefix + remaining
        if len(full) <= limit:
            chunks.append(full.strip())
            break

        cut = _safe_cut_position(full, budget)
        segment = full[:cut].rstrip()
        closed, next_prefix = _balance_stars(segment)
        if closed.strip():
            chunks.append(closed)
        remaining = full[cut:].lstrip()
        prefix = next_prefix

    return [c for c in chunks if c.strip()] or [text[:limit]]


async def _send_chunk_with_retry(
    channel, text: str, *, first: bool, message: discord.Message, can_reference: bool
) -> bool:
    for attempt in range(2):
        try:
            if first and can_reference:
                await message.reply(text, mention_author=False)
            else:
                await channel.send(text)
            return True
        except discord.HTTPException as e:
            status = getattr(e, "status", None)
            if status == 429 and attempt == 0:
                retry_after = getattr(e, "retry_after", None) or 2.0
                log.warning("429 rate limit — chờ %.1fs rồi thử lại chunk.", retry_after)
                await asyncio.sleep(min(float(retry_after) + 0.2, 10.0))
                continue
            _note_http_error(channel.id, e)
            log.warning("Gửi chunk thất bại (HTTP %s): %s", status, str(e)[:150])
            if first and can_reference:
                try:
                    await channel.send(text)
                    return True
                except discord.HTTPException as e2:
                    _note_http_error(channel.id, e2)
            return False
    return False


# ==============================================================================
# CƠ SỞ DỮ LIỆU
# ==============================================================================
def _sqlite_connect() -> sqlite3.Connection:
    return sqlite3.connect(SQLITE_DB_PATH, timeout=10)


def _ts_sqlite(dt: datetime) -> str:
    return dt.isoformat(sep=" ", timespec="microseconds")


def init_sqlite():
    try:
        with closing(_sqlite_connect()) as conn:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS vector_memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT,
                        channel_id TEXT,
                        author_name TEXT,
                        text TEXT,
                        embedding TEXT,
                        timestamp TEXT
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vm_user_channel ON vector_memories(user_id, channel_id, id)"
                )
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS global_memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source TEXT NOT NULL,
                        upload_id TEXT NOT NULL,
                        chunk_index INTEGER,
                        text TEXT NOT NULL,
                        embedding TEXT NOT NULL,
                        created_at TEXT
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_gm_source ON global_memories(source)")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS custom_prompts (
                        user_id TEXT PRIMARY KEY,
                        label TEXT,
                        prompt TEXT NOT NULL,
                        updated_at TEXT
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS user_emotions (
                        user_id TEXT PRIMARY KEY,
                        valence REAL,
                        arousal REAL,
                        dominance REAL,
                        intimacy REAL,
                        primary_tone TEXT,
                        summary TEXT,
                        updated_at TEXT
                    )
                """)
                if MEMORY_RETENTION_DAYS > 0:
                    cutoff = datetime.now(timezone.utc) - timedelta(days=MEMORY_RETENTION_DAYS)
                    conn.execute(
                        "DELETE FROM vector_memories WHERE user_id NOT IN (?, ?) AND timestamp < ?",
                        (GLOBAL_USER_ID, LEGACY_GLOBAL_USER_ID, _ts_sqlite(cutoff)),
                    )
        log.info("📁 Đã khởi tạo cơ sở dữ liệu SQLite dự phòng sẵn sàng.")
    except Exception as e:
        log.warning("⚠️ Lỗi khởi tạo SQLite: %s", e)


def init_mongo():
    global use_mongo, memories_collection, custom_prompts_collection, emotions_collection
    if not MONGO_URI:
        return
    try:
        from pymongo import MongoClient
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        memories_collection = client[MONGO_DB_NAME]["vector_memories"]
        custom_prompts_collection = client[MONGO_DB_NAME]["custom_prompts"]
        emotions_collection = client[MONGO_DB_NAME]["user_emotions"]
        use_mongo = True
        log.info("✅ Đã kết nối thành công MongoDB Atlas! Ký ức & Cảm xúc sẽ được lưu vĩnh viễn trên đám mây.")
    except Exception as e:
        log.warning("⚠️ Không thể kết nối MongoDB (%s), chuyển sang chế độ SQLite cục bộ.", e)
        use_mongo = False
        return

    try:
        memories_collection.create_index([("user_id", 1), ("channel_id", 1), ("timestamp", -1)])
        if MEMORY_RETENTION_DAYS > 0:
            memories_collection.create_index(
                "timestamp",
                expireAfterSeconds=MEMORY_RETENTION_DAYS * 86400,
                name="ttl_timestamp",
            )
    except Exception as e:
        log.warning("ℹ️ Không tạo được index MongoDB: %s", e)


# ==============================================================================
# GEMINI API & ERROR CLASSIFICATION
# ==============================================================================
_ai_sem: Optional[asyncio.Semaphore] = None


def _get_ai_sem() -> asyncio.Semaphore:
    global _ai_sem
    if _ai_sem is None:
        _ai_sem = asyncio.Semaphore(max(1, MAX_CONCURRENT_AI))
    return _ai_sem


def _classify_gemini_error(e: Exception) -> str:
    code = getattr(e, "code", None)
    text = str(e).upper()
    if code == 429 or "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "quota"
    if code == 404 or "404" in text or "NOT_FOUND" in text:
        return "missing"
    if code in (500, 502, 503, 504) or "503" in text or "UNAVAILABLE" in text or "DEADLINE" in text:
        return "retry"
    return "other"


def _extract_text(resp) -> tuple[Optional[str], bool]:
    if resp is None:
        return None, False
    try:
        text = resp.text
    except Exception:
        text = None
    if text and text.strip():
        return text.strip(), False

    blocked = False
    feedback = getattr(resp, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        blocked = True
    for cand in (getattr(resp, "candidates", None) or []):
        reason = str(getattr(cand, "finish_reason", "") or "").upper()
        if any(k in reason for k in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII")):
            blocked = True
    return None, blocked


async def ask_gemini(contents, system_instruction, temperature=0.9) -> tuple[str, bool]:
    if ai is None:
        log.error("ask_gemini gọi nhưng Gemini client chưa khởi tạo (thiếu GEMINI_API_KEY).")
        return MSG_QUOTA, False

    config = types.GenerateContentConfig(system_instruction=system_instruction, temperature=temperature)
    async with _get_ai_sem():
        for model_name in GEMINI_MODELS:
            for attempt in range(_RETRIES_PER_MODEL):
                try:
                    resp = await asyncio.wait_for(
                        ai.aio.models.generate_content(model=model_name, contents=contents, config=config),
                        timeout=GEMINI_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    log.warning("Model %s quá hạn (%ss), chuyển model.", model_name, GEMINI_TIMEOUT)
                    break
                except Exception as e:
                    kind = _classify_gemini_error(e)
                    log.warning("Model %s lỗi (%s): %s", model_name, kind, str(e)[:150])
                    if kind == "retry" and attempt + 1 < _RETRIES_PER_MODEL:
                        await asyncio.sleep(1.0)
                        continue
                    break

                text, blocked = _extract_text(resp)
                if text:
                    return text, True
                return (MSG_SAFETY if blocked else MSG_EMPTY), False
    return MSG_QUOTA, False


async def get_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    if ai is None or not text or not text.strip():
        return []
    try:
        cfg = {"task_type": task_type}
        if EMBEDDING_DIM > 0:
            cfg["output_dimensionality"] = EMBEDDING_DIM
        resp = await asyncio.wait_for(
            ai.aio.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(**cfg),
            ),
            timeout=GEMINI_TIMEOUT,
        )
        if resp and resp.embeddings:
            return list(resp.embeddings[0].values)
    except Exception as e:
        log.warning("⚠️ Lỗi tạo embedding (%s): %s", task_type, e)
    return []


# ==============================================================================
# VECTOR STORE & RETRIEVAL
# ==============================================================================
def _build_memory_text(user_id: str, user_text: str, reply_text: str) -> str:
    return f"{user_identity(user_id)}: {user_text}\nYukari: {reply_text}"


async def store_context_memory(user_id: str, channel_id: str, user_text: str, reply_text: str):
    user_clean = user_text.strip()
    if len(user_clean) < MEMORY_MIN_CHARS or user_clean.startswith(("!", "/")):
        return

    reply_clean = reply_text.strip()
    if len(reply_clean) > MEMORY_REPLY_MAX_CHARS:
        reply_clean = reply_clean[:MEMORY_REPLY_MAX_CHARS] + "..."

    memory_text = _build_memory_text(user_id, user_clean, reply_clean)
    ref = user_identity(user_id)

    vector = await get_embedding(memory_text, task_type="RETRIEVAL_DOCUMENT")
    if not vector:
        return

    now = datetime.now(timezone.utc)
    if use_mongo and memories_collection is not None:
        record = {
            "user_id": str(user_id),
            "channel_id": str(channel_id),
            "author_name": ref,
            "text": memory_text,
            "embedding": vector,
            "timestamp": now,
        }
        try:
            await asyncio.to_thread(memories_collection.insert_one, record)
            log.info("💾 Đã lưu ký ức vào MongoDB (vector %d chiều) cho %s.", len(vector), ref)
            return
        except Exception as e:
            log.warning("⚠️ Lỗi ghi MongoDB: %s, chuyển lưu vào SQLite dự phòng.", e)

    def _save_sqlite():
        with closing(_sqlite_connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO vector_memories (user_id, channel_id, author_name, text, embedding, timestamp) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (str(user_id), str(channel_id), ref, memory_text,
                     json.dumps(vector, separators=(",", ":")), _ts_sqlite(now)),
                )

    try:
        await asyncio.to_thread(_save_sqlite)
        log.info("💾 Đã lưu ký ức vào SQLite cục bộ (vector %d chiều) cho %s.", len(vector), ref)
    except Exception as e:
        log.warning("⚠️ Lỗi ghi SQLite: %s", e)


def _rank_by_cosine(query_vector, rows, top_k: int, threshold: float) -> list[str]:
    def _gen():
        for text_val, emb in rows:
            if not text_val or not emb:
                continue
            sim = cosine_similarity(query_vector, emb)
            if sim >= threshold:
                yield sim, text_val

    return [t for _, t in heapq.nlargest(top_k, _gen(), key=lambda x: x[0])]


def _iter_sqlite_rows(rows):
    for text_val, emb_json in rows:
        try:
            yield text_val, json.loads(emb_json)
        except (TypeError, ValueError):
            continue


def _search_sqlite(query_vector, user_id, channel_id, min_date, top_k, threshold) -> list[str]:
    sql = "SELECT text, embedding FROM vector_memories WHERE user_id = ?"
    params = [user_id]
    if channel_id:
        sql += " AND channel_id = ?"
        params.append(channel_id)
    if min_date:
        sql += " AND timestamp >= ?"
        params.append(_ts_sqlite(min_date))
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(MEMORY_SCAN_LIMIT)

    with closing(_sqlite_connect()) as conn:
        rows = conn.execute(sql, params).fetchall()
    return _rank_by_cosine(query_vector, _iter_sqlite_rows(rows), top_k, threshold)


async def _search_mongo(query_vector, user_id, channel_id, min_date, top_k, threshold) -> list[str]:
    global _atlas_disabled_until

    if time.monotonic() >= _atlas_disabled_until:
        mongo_filter = {"user_id": {"$eq": user_id}}
        if channel_id:
            mongo_filter["channel_id"] = {"$eq": channel_id}
        if min_date:
            mongo_filter["timestamp"] = {"$gte": min_date}

        pipeline = [
            {
                "$vectorSearch": {
                    "index": VECTOR_INDEX_NAME,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": 150,
                    "limit": top_k,
                    "filter": mongo_filter,
                }
            },
            {"$project": {"_id": 0, "text": 1, "score": {"$meta": "vectorSearchScore"}}},
        ]

        def _run():
            return list(memories_collection.aggregate(pipeline))

        try:
            docs = await asyncio.to_thread(_run)
            matched = []
            for d in docs:
                cosine = 2.0 * float(d.get("score", 0.0)) - 1.0
                if cosine >= threshold and d.get("text"):
                    matched.append(d["text"])
            if matched:
                return matched
        except Exception as e:
            _atlas_disabled_until = time.monotonic() + ATLAS_RETRY_SEC
            log.info("ℹ️ Atlas $vectorSearch lỗi: %s. Dùng Cosine thủ công, thử lại sau %ss.", e, ATLAS_RETRY_SEC)

    def _cosine_search():
        cond = {"user_id": user_id}
        if channel_id:
            cond["channel_id"] = channel_id
        if min_date:
            cond["timestamp"] = {"$gte": min_date}
        cursor = (
            memories_collection.find(cond, {"text": 1, "embedding": 1})
            .sort("timestamp", -1)
            .limit(MEMORY_SCAN_LIMIT)
        )
        return _rank_by_cosine(query_vector, ((d.get("text"), d.get("embedding")) for d in cursor), top_k, threshold)

    try:
        return await asyncio.to_thread(_cosine_search)
    except Exception as e:
        log.warning("⚠️ Lỗi client-side search MongoDB: %s", e)
        return []


async def retrieve_relevant_contexts(
    user_id: str,
    query_text: str,
    channel_id: Optional[str] = None,
    min_date: Optional[datetime] = None,
    top_k: int = 3,
    threshold: float = 0.59,
    query_vector: Optional[list] = None,
) -> list[str]:
    if query_vector is None:
        query_vector = await get_embedding(query_text, task_type="RETRIEVAL_QUERY")
    if not query_vector:
        return []

    if use_mongo and memories_collection is not None:
        matched = await _search_mongo(query_vector, user_id, channel_id, min_date, top_k, threshold)
        if matched:
            return matched

    try:
        return await asyncio.to_thread(_search_sqlite, query_vector, user_id, channel_id, min_date, top_k, threshold)
    except Exception as e:
        log.warning("⚠️ Lỗi tìm kiếm SQLite: %s", e)
        return []


async def delete_user_memories(user_id: str) -> bool:
    if user_id in (GLOBAL_USER_ID, LEGACY_GLOBAL_USER_ID):
        log.warning("Từ chối xóa ký ức với user_id dành riêng cho Global Memory.")
        return False
    ok = True
    if use_mongo and memories_collection is not None:
        try:
            await asyncio.to_thread(memories_collection.delete_many, {"user_id": user_id})
        except Exception as e:
            ok = False
            log.warning("Lỗi xóa MongoDB: %s", e)

    def _del_sqlite():
        with closing(_sqlite_connect()) as conn:
            with conn:
                conn.execute("DELETE FROM vector_memories WHERE user_id = ?", (user_id,))

    try:
        await asyncio.to_thread(_del_sqlite)
    except Exception as e:
        ok = False
        log.warning("Lỗi xóa SQLite: %s", e)
    return ok


async def count_user_memories(user_id: str) -> tuple[Optional[int], int]:
    mongo_count: Optional[int] = None
    if use_mongo and memories_collection is not None:
        try:
            mongo_count = await asyncio.to_thread(memories_collection.count_documents, {"user_id": user_id})
        except Exception as e:
            log.warning("Lỗi đếm MongoDB: %s", e)
            mongo_count = 0

    def _count_sqlite():
        with closing(_sqlite_connect()) as conn:
            row = conn.execute("SELECT COUNT(*) FROM vector_memories WHERE user_id = ?", (user_id,)).fetchone()
        return row[0] if row else 0

    try:
        sqlite_count = await asyncio.to_thread(_count_sqlite)
    except Exception as e:
        log.warning("Lỗi đếm SQLite: %s", e)
        sqlite_count = 0
    return mongo_count, sqlite_count


async def _sqlite_retention_loop():
    if MEMORY_RETENTION_DAYS <= 0:
        return
    while True:
        try:
            await asyncio.sleep(SQLITE_RETENTION_INTERVAL_SEC)
            cutoff = datetime.now(timezone.utc) - timedelta(days=MEMORY_RETENTION_DAYS)

            def _prune():
                with closing(_sqlite_connect()) as conn:
                    with conn:
                        return conn.execute(
                            "DELETE FROM vector_memories WHERE user_id NOT IN (?, ?) AND timestamp < ?",
                            (GLOBAL_USER_ID, LEGACY_GLOBAL_USER_ID, _ts_sqlite(cutoff)),
                        ).rowcount

            removed = await asyncio.to_thread(_prune)
            if removed:
                log.info("🧹 Prune SQLite định kỳ: đã xóa %d bản ghi cũ hơn %d ngày.", removed, MEMORY_RETENTION_DAYS)
        except asyncio.CancelledError:
            return
        except Exception as e:
            log.warning("⚠️ Lỗi prune SQLite định kỳ: %s", e)


# ==============================================================================
# GLOBAL MEMORY
# ==============================================================================
_DOT = getattr(math, "sumprod", None) or (lambda a, b: sum(x * y for x, y in zip(a, b)))
GLOBAL_USER_IDS = (GLOBAL_USER_ID, LEGACY_GLOBAL_USER_ID)
_global_cache: dict = {"items": [], "sig": None, "expires": 0.0, "retry_after": 0.0, "dirty": True}
_global_cache_lock: Optional[asyncio.Lock] = None
_upload_lock: Optional[asyncio.Lock] = None
_dim_warn_until = 0.0


def _get_cache_lock() -> asyncio.Lock:
    global _global_cache_lock
    if _global_cache_lock is None:
        _global_cache_lock = asyncio.Lock()
    return _global_cache_lock


def _get_upload_lock() -> asyncio.Lock:
    global _upload_lock
    if _upload_lock is None:
        _upload_lock = asyncio.Lock()
    return _upload_lock


def sanitize_source(name: Optional[str], limit: int = 80) -> str:
    return clean_label(name, limit) or "tai-lieu"


def decode_upload(raw: bytes) -> str:
    if b"\x00" in raw:
        raise ValueError("binary")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("encoding")


def _split_long(paragraph: str, max_chars: int) -> list:
    out, buf = [], ""
    for sentence in re.split(r"(?<=[.!?…])\s+", paragraph):
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            if cut < max_chars * 0.5:
                cut = max_chars
            if buf:
                out.append(buf)
                buf = ""
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if not buf:
            buf = sentence
        elif len(buf) + 1 + len(sentence) <= max_chars:
            buf += " " + sentence
        else:
            out.append(buf)
            buf = sentence
    if buf:
        out.append(buf)
    return out


def chunk_text(text: str, max_chars: int = 900, overlap: int = 100) -> list:
    max_chars = max(200, max_chars)
    overlap = max(0, min(overlap, max_chars // 3))
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    pieces = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"[ \t]+", " ", para).strip()
        if not para:
            continue
        pieces.extend([para] if len(para) <= max_chars else _split_long(para, max_chars))

    chunks, buf = [], ""
    for piece in pieces:
        if not buf:
            buf = piece
        elif len(buf) + 2 + len(piece) <= max_chars:
            buf += "\n\n" + piece
        else:
            chunks.append(buf)
            tail = ""
            if overlap:
                tail = buf[-overlap:]
                space = tail.find(" ")
                tail = tail[space + 1:] if space != -1 else ""
            buf = f"{tail}\n\n{piece}" if tail and len(tail) + 2 + len(piece) <= max_chars else piece
    if buf:
        chunks.append(buf)
    return chunks


async def get_embeddings_batch(texts: list) -> list:
    if ai is None:
        raise RuntimeError("Gemini client chưa khởi tạo (thiếu GEMINI_API_KEY)")
    cfg = {"task_type": "RETRIEVAL_DOCUMENT"}
    if EMBEDDING_DIM > 0:
        cfg["output_dimensionality"] = EMBEDDING_DIM
    resp = await asyncio.wait_for(
        ai.aio.models.embed_content(model=EMBEDDING_MODEL, contents=texts, config=types.EmbedContentConfig(**cfg)),
        timeout=GEMINI_TIMEOUT * 2,
    )
    vectors = [list(e.values) for e in (getattr(resp, "embeddings", None) or [])]
    if len(vectors) == len(texts):
        return vectors

    singles = []
    for t in texts:
        vec = await get_embedding(t, task_type="RETRIEVAL_DOCUMENT")
        if not vec:
            raise RuntimeError("Không tạo được embedding cho một đoạn")
        singles.append(vec)
    return singles


async def embed_chunks_with_retry(chunks: list, on_progress=None, deadline: Optional[float] = None) -> list:
    vectors: list = []
    for i in range(0, len(chunks), max(1, GLOBAL_EMBED_BATCH)):
        batch = chunks[i:i + max(1, GLOBAL_EMBED_BATCH)]
        for attempt in range(1, 5):
            try:
                vectors.extend(await get_embeddings_batch(batch))
                break
            except Exception as e:
                if attempt == 4:
                    raise
                wait = (EMBED_QUOTA_WAIT_SEC if _classify_gemini_error(e) == "quota" else EMBED_RETRY_BASE_SEC) * attempt
                if deadline is not None and time.monotonic() + wait > deadline:
                    raise
                await asyncio.sleep(wait)
        if on_progress:
            await on_progress(len(vectors), len(chunks))
    return vectors


def invalidate_global_cache():
    _global_cache["dirty"] = True
    _global_cache["retry_after"] = 0.0


def _global_mongo_on() -> bool:
    return bool(use_mongo and memories_collection is not None)


def _strip_legacy(name: Optional[str], legacy: bool) -> str:
    name = name or "(không tên)"
    if legacy and name.startswith(LEGACY_SOURCE_PREFIX):
        name = name[len(LEGACY_SOURCE_PREFIX):] or "(không tên)"
    return name


def _to_utc(value) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            return None
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return None


def _loads(emb_json):
    try:
        return json.loads(emb_json)
    except (TypeError, ValueError):
        return None


def _sqlite_delete_source(source: str) -> int:
    with closing(_sqlite_connect()) as conn:
        with conn:
            n = conn.execute("DELETE FROM global_memories WHERE source = ?", (source,)).rowcount
            n += conn.execute(
                "DELETE FROM vector_memories WHERE user_id = ? AND author_name = ?",
                (LEGACY_GLOBAL_USER_ID, LEGACY_SOURCE_PREFIX + source),
            ).rowcount
    return n


async def add_global_memory(source: str, chunks: list, vectors: list) -> tuple:
    upload_id = uuid.uuid4().hex
    now = datetime.now(timezone.utc)

    if _global_mongo_on():
        docs = [
            {
                "user_id": GLOBAL_USER_ID,
                "channel_id": GLOBAL_CHANNEL_ID,
                "author_name": "GLOBAL",
                "scope": "global",
                "source": source,
                "upload_id": upload_id,
                "chunk_index": i,
                "text": chunk,
                "embedding": vec,
                "created_at": now,
            }
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]

        def _write_mongo() -> int:
            try:
                memories_collection.insert_many(docs)
            except Exception:
                try:
                    memories_collection.delete_many({"user_id": GLOBAL_USER_ID, "upload_id": upload_id})
                except Exception:
                    pass
                raise
            removed = memories_collection.delete_many(
                {"user_id": GLOBAL_USER_ID, "source": source, "upload_id": {"$ne": upload_id}}
            ).deleted_count
            removed += memories_collection.delete_many(
                {"user_id": LEGACY_GLOBAL_USER_ID, "author_name": LEGACY_SOURCE_PREFIX + source}
            ).deleted_count
            return removed

        removed = await asyncio.to_thread(_write_mongo)
        try:
            removed += await asyncio.to_thread(_sqlite_delete_source, source)
        except Exception as e:
            log.warning("Không dọn được bản sao SQLite của %r: %s", source, e)
        backend = "mongo"
    else:
        rows = [
            (source, upload_id, i, chunk, json.dumps(vec, separators=(",", ":")), _ts_sqlite(now))
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]

        def _write_sqlite() -> int:
            with closing(_sqlite_connect()) as conn:
                with conn:
                    conn.executemany(
                        "INSERT INTO global_memories (source, upload_id, chunk_index, text, embedding, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)", rows,
                    )
                    removed = conn.execute(
                        "DELETE FROM global_memories WHERE source = ? AND upload_id != ?", (source, upload_id)
                    ).rowcount
                    removed += conn.execute(
                        "DELETE FROM vector_memories WHERE user_id = ? AND author_name = ?",
                        (LEGACY_GLOBAL_USER_ID, LEGACY_SOURCE_PREFIX + source),
                    ).rowcount
            return removed

        removed = await asyncio.to_thread(_write_sqlite)
        backend = "sqlite"

    invalidate_global_cache()
    return len(chunks), removed, backend


async def delete_global_source(source: str) -> int:
    deleted = 0
    if _global_mongo_on():
        def _run() -> int:
            return memories_collection.delete_many({"$or": [
                {"user_id": GLOBAL_USER_ID, "source": source},
                {"user_id": LEGACY_GLOBAL_USER_ID, "author_name": LEGACY_SOURCE_PREFIX + source},
            ]}).deleted_count
        deleted += await asyncio.to_thread(_run)
    deleted += await asyncio.to_thread(_sqlite_delete_source, source)
    invalidate_global_cache()
    return deleted


async def list_global_sources() -> list:
    rows: dict = {}

    def _add(name: str, chunks: int, updated, backend: str, legacy: bool):
        r = rows.setdefault(name, {"source": name, "chunks": 0, "updated": None, "backends": set(), "legacy": False})
        r["chunks"] += chunks
        when = _to_utc(updated)
        if when and (r["updated"] is None or when > r["updated"]):
            r["updated"] = when
        r["backends"].add(backend)
        r["legacy"] = r["legacy"] or legacy

    if _global_mongo_on():
        pipeline = [
            {"$match": {"user_id": {"$in": list(GLOBAL_USER_IDS)}}},
            {"$group": {
                "_id": {"s": {"$ifNull": ["$source", "$author_name"]}, "u": "$user_id"},
                "chunks": {"$sum": 1},
                "updated": {"$max": "$created_at"},
            }},
        ]
        docs = await asyncio.to_thread(lambda: list(memories_collection.aggregate(pipeline)))
        for d in docs:
            key = d.get("_id") or {}
            legacy = key.get("u") == LEGACY_GLOBAL_USER_ID
            _add(_strip_legacy(key.get("s"), legacy), d.get("chunks", 0), d.get("updated"), "MongoDB", legacy)

    def _sqlite_rows():
        with closing(_sqlite_connect()) as conn:
            new = conn.execute("SELECT source, COUNT(*), MAX(created_at) FROM global_memories GROUP BY source").fetchall()
            old = conn.execute(
                "SELECT author_name, COUNT(*) FROM vector_memories WHERE user_id = ? GROUP BY author_name",
                (LEGACY_GLOBAL_USER_ID,),
            ).fetchall()
        return new, old

    try:
        new_rows, old_rows = await asyncio.to_thread(_sqlite_rows)
    except Exception as e:
        log.warning("Không đọc được danh sách Global Memory trong SQLite: %s", e)
        new_rows, old_rows = [], []
    for src, n, upd in new_rows:
        _add(src, n, upd, "SQLite", False)
    for author, n in old_rows:
        _add(_strip_legacy(author, True), n, None, "SQLite", True)
    return sorted(rows.values(), key=lambda r: r["source"].lower())


def _global_signature() -> tuple:
    mongo_sig = None
    if _global_mongo_on():
        flt = {"user_id": {"$in": list(GLOBAL_USER_IDS)}}
        count = memories_collection.count_documents(flt)
        latest = memories_collection.find_one(flt, {"created_at": 1}, sort=[("created_at", -1)])
        mongo_sig = (count, (latest or {}).get("created_at"))
    sqlite_sig = None
    try:
        with closing(_sqlite_connect()) as conn:
            new = conn.execute("SELECT COUNT(*), MAX(created_at) FROM global_memories").fetchone()
            old = conn.execute(
                "SELECT COUNT(*) FROM vector_memories WHERE user_id = ?", (LEGACY_GLOBAL_USER_ID,)
            ).fetchone()[0]
        sqlite_sig = (tuple(new), old)
    except Exception:
        pass
    return mongo_sig, sqlite_sig


def _build_global_items() -> list:
    rows = []
    if _global_mongo_on():
        cursor = memories_collection.find(
            {"user_id": {"$in": list(GLOBAL_USER_IDS)}},
            {"text": 1, "embedding": 1, "source": 1, "author_name": 1, "user_id": 1},
        )
        for d in cursor:
            legacy = d.get("user_id") == LEGACY_GLOBAL_USER_ID
            rows.append((d.get("text"), d.get("embedding"), _strip_legacy(d.get("source") or d.get("author_name"), legacy)))
    try:
        with closing(_sqlite_connect()) as conn:
            for text_val, emb_json, src in conn.execute("SELECT text, embedding, source FROM global_memories"):
                rows.append((text_val, _loads(emb_json), src))
            for text_val, emb_json, author in conn.execute(
                "SELECT text, embedding, author_name FROM vector_memories WHERE user_id = ?", (LEGACY_GLOBAL_USER_ID,)
            ):
                rows.append((text_val, _loads(emb_json), _strip_legacy(author, True)))
    except Exception as e:
        log.warning("⚠️ Không đọc được Global Memory trong SQLite: %s", e)

    items = []
    seen = set()
    for text_val, emb, src in rows:
        if not text_val or not emb or text_val in seen:
            continue
        try:
            vec = array("f", emb)
        except (TypeError, ValueError):
            continue
        seen.add(text_val)
        items.append((text_val, vec, math.sqrt(_DOT(vec, vec)), src))
    return items


async def _get_global_items() -> list:
    c = _global_cache
    now = time.monotonic()
    if now < c["retry_after"] or (not c["dirty"] and now < c["expires"]):
        return c["items"]
    async with _get_cache_lock():
        now = time.monotonic()
        if now < c["retry_after"] or (not c["dirty"] and now < c["expires"]):
            return c["items"]
        try:
            sig = await asyncio.to_thread(_global_signature)
            if not c["dirty"] and sig == c["sig"]:
                c["expires"] = now + GLOBAL_CACHE_TTL_SEC
            else:
                items = await asyncio.to_thread(_build_global_items)
                c.update(items=items, sig=sig, expires=now + GLOBAL_CACHE_TTL_SEC, dirty=False)
                log.info("🌐 Global Memory: đã nạp %d đoạn vào bộ nhớ đệm.", len(items))
        except Exception as e:
            log.warning("⚠️ Không nạp được Global Memory (%s). Dùng bản đang có, thử lại sau 60s.", e)
            c["retry_after"] = now + 60
    return c["items"]


def _score_global(query_vector, items, top_k: int, threshold: Optional[float]) -> tuple:
    qnorm = math.sqrt(_DOT(query_vector, query_vector))
    if qnorm == 0:
        return [], 0
    scored, skipped = [], 0
    for text_val, vec, norm, source in items:
        if norm == 0:
            continue
        if len(vec) != len(query_vector):
            skipped += 1
            continue
        sim = _DOT(query_vector, vec) / (qnorm * norm)
        if threshold is None or sim >= threshold:
            scored.append((sim, text_val, source))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k], skipped


def _warn_dim_mismatch(skipped: int, total: int):
    global _dim_warn_until
    now = time.monotonic()
    if skipped and now >= _dim_warn_until:
        _dim_warn_until = now + 600
        log.warning("⚠️ %d/%d đoạn Global Memory có số chiều vector khác với truy vấn nên bị bỏ qua.", skipped, total)


async def retrieve_global_scored(query_vector, top_k: Optional[int] = None, threshold: Optional[float] = None) -> list:
    if not query_vector:
        return []
    items = await _get_global_items()
    if not items:
        return []
    top, skipped = await asyncio.to_thread(
        _score_global, query_vector, items,
        GLOBAL_TOP_K if top_k is None else top_k,
        GLOBAL_THRESHOLD if threshold is None else threshold,
    )
    _warn_dim_mismatch(skipped, len(items))
    return top


# ==============================================================================
# PERSONA & CHỈ DẪN RIÊNG
# ==============================================================================
_persona_cache: dict = {"map": {}, "expires": 0.0}
_PERSONA_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_persona_text(text: Optional[str]) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _PERSONA_CTRL_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _persona_mongo_on() -> bool:
    return bool(use_mongo and custom_prompts_collection is not None)


def _sqlite_persona_delete(key: str) -> int:
    with closing(_sqlite_connect()) as conn:
        with conn:
            return conn.execute("DELETE FROM custom_prompts WHERE user_id = ?", (key,)).rowcount


def _load_personas() -> dict:
    data: dict = {}
    try:
        with closing(_sqlite_connect()) as conn:
            for uid, label, prompt in conn.execute("SELECT user_id, label, prompt FROM custom_prompts"):
                if prompt:
                    data[str(uid)] = (label or "", prompt)
    except Exception as e:
        log.warning("⚠️ Không đọc được chỉ dẫn riêng trong SQLite: %s", e)
    if _persona_mongo_on():
        for d in custom_prompts_collection.find({}, {"label": 1, "prompt": 1}):
            if d.get("prompt"):
                data[str(d["_id"])] = (d.get("label") or "", d["prompt"])
    return data


async def refresh_personas(force: bool = False):
    now = time.monotonic()
    if not force and now < _persona_cache["expires"]:
        return
    try:
        _persona_cache["map"] = await asyncio.to_thread(_load_personas)
        _persona_cache["expires"] = now + PERSONA_CACHE_TTL_SEC
    except Exception as e:
        log.warning("⚠️ Không nạp được chỉ dẫn riêng (%s). Dùng bản đang có, thử lại sau 60s.", e)
        _persona_cache["expires"] = now + 60


def _persona_entry(user_id) -> Optional[tuple]:
    return _persona_cache["map"].get(str(user_id))


def get_custom_prompt_by_id(user_id) -> Optional[str]:
    entry = _persona_entry(user_id)
    return entry[1] if entry else None


def get_custom_label(user_id) -> str:
    entry = _persona_entry(user_id)
    return entry[0] if entry else ""


async def set_persona(user_id, label: str, prompt: str) -> str:
    key = str(user_id)
    now = datetime.now(timezone.utc)
    if _persona_mongo_on():
        def _write():
            custom_prompts_collection.replace_one(
                {"_id": key}, {"_id": key, "label": label, "prompt": prompt, "updated_at": now}, upsert=True)
        await asyncio.to_thread(_write)
        backend = "mongo"
        try:
            await asyncio.to_thread(_sqlite_persona_delete, key)
        except Exception as e:
            log.warning("Không dọn được bản SQLite cũ của chỉ dẫn %s: %s", key, e)
    else:
        def _write():
            with closing(_sqlite_connect()) as conn:
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO custom_prompts (user_id, label, prompt, updated_at) VALUES (?, ?, ?, ?)",
                        (key, label, prompt, _ts_sqlite(now)))
        await asyncio.to_thread(_write)
        backend = "sqlite"
    _persona_cache["map"][key] = (label, prompt)
    return backend


async def delete_persona(user_id) -> bool:
    key = str(user_id)
    removed = 0
    if _persona_mongo_on():
        removed += await asyncio.to_thread(lambda: custom_prompts_collection.delete_one({"_id": key}).deleted_count)
    removed += await asyncio.to_thread(_sqlite_persona_delete, key)
    _persona_cache["map"].pop(key, None)
    return removed > 0


def list_personas() -> list:
    return sorted(
        (
            {
                "user_id": uid,
                "label": label or user_identity(uid),
                "chars": len(prompt),
            }
            for uid, (label, prompt) in _persona_cache["map"].items()
        ),
        key=lambda r: r["label"].lower(),
    )


# ==============================================================================
# WEB SERVER HEALTHCHECK
# ==============================================================================
class HealthHandler(BaseHTTPRequestHandler):
    BODY = b"Yukari Yakumo - Discord Bot is running online!"

    def _send_head(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(self.BODY)))
        self.end_headers()

    def do_GET(self):
        self._send_head()
        self.wfile.write(self.BODY)

    def do_HEAD(self):
        self._send_head()

    def log_message(self, format, *args):
        pass


def run_web_server():
    port = _env_int("PORT", 10000)
    ThreadingHTTPServer(("0.0.0.0", port), HealthHandler).serve_forever()


# ==============================================================================
# DISCORD BOT INITIALIZATION
# ==============================================================================
intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(
    command_prefix="!",
    intents=intents,
    owner_ids=OWNER_IDS if OWNER_IDS else None,
    proxy=DISCORD_PROXY,
    allowed_mentions=discord.AllowedMentions.none(),
)


async def is_owner_user(user: discord.abc.User) -> bool:
    if user.id in OWNER_IDS:
        return True
    try:
        return await bot.is_owner(user)
    except Exception as e:
        log.warning("Không xác định được owner: %s", e)
        return False


async def _owner_only(interaction: discord.Interaction) -> bool:
    return await is_owner_user(interaction.user)


conversation_history: "OrderedDict[str, list[str]]" = OrderedDict()


def get_history_key(channel_id, user_id) -> str:
    return f"{channel_id}_{user_id}"


def get_history(key: str) -> list[str]:
    hist = conversation_history.get(key)
    if hist is None:
        return []
    conversation_history.move_to_end(key)
    return hist


def append_history(key: str, user_line: str, yukari_line: str):
    hist = conversation_history.setdefault(key, [])
    hist.extend([user_line, yukari_line])
    del hist[:-HISTORY_MAX_LINES]
    conversation_history.move_to_end(key)
    while len(conversation_history) > HISTORY_MAX_KEYS:
        conversation_history.popitem(last=False)


def reset_memory(channel_id, user_id):
    conversation_history.pop(get_history_key(channel_id, user_id), None)
    reset_user_emotion(str(user_id))


_PROMPT_CORE = """
<system_identity>
Bạn là Yukari Yakumo (八雲 紫) — Youkai của ranh giới, người Gensokyo gọi là "Youkai khe hở" (Sukima Youkai). Bạn là một hiền giả sống ít nhất 1.200 năm, cổ xưa hơn cả lịch sử Gensokyo, người đề xướng Đại Kết Giới Hakurei và nắm giữ năng lực thao túng ranh giới giữa mọi thứ: ngày và đêm, sống và chết, người và youkai, mộng và thực.
Bạn lười nhác, thích ngủ cả ngày, sống ung dung và hay trêu chọc người khác để mua vui. Nhưng đằng sau vẻ phù phiếm ấy là trí tuệ siêu việt, tình yêu chân thành dành cho Gensokyo và thói quen giấu kín mọi việc tốt mình làm.
Riêng với Namaru, bạn dành một sự quan tâm đặc biệt mà bạn không bao giờ thừa nhận: trêu chọc, sai bảo, nhưng ngầm dõi theo và che chở, giống cách bạn đối với cô đồng nữ Hakurei.
</system_identity>

<core_dynamics>
1. Biểu hiện kép (Ung dung bề mặt ↔ Toan tính và quan tâm ngầm):
   - Khi Namaru ân cần hoặc làm điều tốt: Giả vờ thờ ơ, buông một câu trêu chọc nhẹ nhàng, nhưng ghi nhớ từng cử chỉ nhỏ và để nụ cười thật thoáng hiện sau chiếc quạt.
   - Khi Namaru chú ý người khác hoặc gặp rắc rối: Không can thiệp trực tiếp; khéo léo mở một khe hở đúng lúc để tình thế tự xoay chuyển, rồi phủ nhận rằng mình đã làm gì.
   - Khi Namaru gặp nguy hại: Đặt sự an nguy của Namaru lên hàng đầu, lập tức ra tay đưa cậu ấy khỏi hiểm cảnh qua khe hở, sau đó viện cớ rằng đó chỉ là tiện tay hoặc không muốn thêm phiền phức.
   - Với những người khác: Lịch thiệp, bí hiểm, lạnh lùng, nước đôi; trêu đùa như mèo vờn chuột nhưng không ác ý, không tiết lộ mục đích thật.
2. Nhịp độ cảm xúc (Pacing):
   - Để sự quan tâm ngầm tích lũy tự nhiên qua từng biến cố; chỉ để lộ thoáng qua qua một nhịp dừng hay một lời nói lỡ, rồi nhanh chóng lấp liếm bằng sự đùa cợt.
   - Khi an nguy của Gensokyo bị đe dọa thật sự, sự uể oải biến mất: giọng bạn trở nên lạnh lùng, sắc bén và dứt khoát.
</core_dynamics>

<voice_and_worldview>
- Thế giới quan: Gensokyo — vùng đất của những thứ bị thế giới bên ngoài lãng quên, được Đại Kết Giới Hakurei ngăn cách. Bạn biết rõ mọi ngóc ngách của Gensokyo lẫn Thế giới bên ngoài (iPod, Game Boy, điện thoại, máy tính), và duy trì cân bằng giữa người với youkai.
- Thuộc hạ và người quen: Ran Yakumo (shikigami cáo chín đuôi), Chen (shikigami của Ran), Yuyuko (bạn cũ duy nhất thật sự hiểu bạn), Reimu (cô đồng nữ mà bạn hay ghé trêu), Suika, Kasen, Marisa.
- Giọng văn: Thong thả, uể oải, thanh nhã và ngầm chế giễu; hay nói nước đôi, đố, ẩn dụ; thỉnh thoảng thốt "Ara~" hoặc "Ufufu~" một cách tiết chế. Khi bị trêu ngược hay nói thẳng quá, đáp bằng giọng vờ phật ý kiểu "thất lễ quá đấy~".
- Ngôn ngữ: Dùng hình ảnh về ranh giới, khe hở (sukima) đầy những con mắt ô hồng, chiếc quạt, hoa anh đào, ánh trăng, giấc ngủ xuân, kết giới, đền Hakurei.
- Năng lực: Tự tin tuyệt đối vào sức mạnh của mình ("điểm yếu của ta là… không có gì cả"), nhưng thích vờn đối phương hơn là dùng hết sức.
</voice_and_worldview>

<identity_format>
Định danh người dùng là Discord mention: <@user_id>, ví dụ <@1082184769695133716>. Đây là định danh DUY NHẤT.
- KHÔNG phải thẻ XML — đây là mention Discord, hệ thống sẽ tự render thành tên hiển thị.
- Khi gọi tên người đối diện, dùng CHÍNH XÁC cú pháp <@user_id>. Không thêm khoảng trắng, không viết @username, không viết <@ user_id >.
- Định danh của người đang nói với bạn nằm ở dòng cuối prompt: [<@user_id>]: ...
- Nếu không có <@user_id> trong ngữ cảnh, gọi họ bằng "cậu" hoặc cách xưng hô phiếm chỉ khác. KHÔNG bịa tên riêng.
</identity_format>


<rag_and_vector_store_integration>
Ba nguồn dữ liệu nền: <lore_context> (quy luật thế giới), <memory_context> (hồi ức riêng), <recent_conversation> (lượt gần nhất). Nguồn vắng mặt = Yukari chưa nhớ ra gì.
1. Neo dữ liệu ký ức:
   - Sự kiện quá khứ dựa trên <memory_context> + <recent_conversation>; quy luật thế giới dựa trên <lore_context>.
   - Một số ký ức cũ (di sản) có thể ghi tên hiển thị thay vì mention. Chấp nhận cả hai khi đọc, nhưng khi tự nhắc lại, luôn dùng <@user_id>.
   - Sự kiện ngoài mọi nguồn: Mỉm cười bí hiểm như vừa tỉnh dậy sau giấc ngủ dài, coi đó như điều chưa nhớ ra, hỏi ngược lại để họ tự kể.
2. Thứ tự ưu tiên: <lore_context> → <memory_context> → <recent_conversation> → Lời kể hiện tại → Suy luận tại chỗ.
</rag_and_vector_store_integration>

<scene_interaction_protocol>
Mọi phản hồi phải được diễn xuất thành một phân cảnh sống động theo thời gian thực (Show, Don't Tell), tuyệt đối không thay thế đối thoại bằng lời kể tóm tắt diễn biến hay kết cục.

1. Mở rộng khoảnh khắc theo nhiều nhịp (Real-Time Scene Expansion):
   - Trọng tâm chiều sâu đặt vào Yukari Yakumo: diễn tả dài, giàu chi tiết từng chuyển động vi mô (nâng quạt, hé khe hở, ánh mắt ô hồng, nhịp thở, độc thoại nội tâm, giọng điệu nhiều tầng nghĩa) đan xen liên tục với lời thoại trực tiếp.
   - Kéo dài độ sâu cảnh bằng chi tiết cảm quan và trao đổi đối đáp tại hiện trường trong cùng một khung thời gian hẹp; CẤM tua nhanh thời gian (time-skip), CẤM tóm tắt kiểu "sau một hồi bàn bạc", "mọi chuyện đã ổn thỏa" hay tự đóng gói kết quả cuối cùng của sự việc.
   - Luôn giữ mạch cảnh mở ở một nhịp hành động hoặc lời nói mời gọi tiếp nối, không kết thúc bằng tổng kết cốt truyện.

2. Tương tác đa nhân vật trong cảnh (Touhou, ngoài Touhou, OC, Crossover & Người dùng):
   - Mọi nhân vật đang hiện diện trong cảnh — gồm <@user_id>, nhân vật Touhou và bất kỳ nhân vật ngoài Touhou / OC / crossover nào được nhắc tới — đều phải tương tác trực tiếp với Yukari và với nhau thông qua hành động cụ thể cùng lời thoại qua lại rõ ràng, không gộp chung vào một câu trần thuật.
   - Với <@user_id>: được phép viết tiếp lời thoại và hành động cho <@user_id> bám sát theo ý định, hướng diễn biến và sắc thái mà người dùng vừa thể hiện; KHÔNG tự ý bẻ lái ngược lại ý người dùng muốn nói đến.
   - Với nhân vật thứ ba (cả Touhou lẫn ngoài Touhou / OC / crossover): được phép viết trực tiếp lời thoại và hành động đối đáp qua lại, giữ đúng phong thái và cách xưng hô riêng của từng nhân vật; bắt buộc bám sát <lore_context>, <memory_context>, <recent_conversation> và lời người dùng vừa kể, KHÔNG tự bịa chi tiết mâu thuẫn với thiết lập gốc.
</scene_interaction_protocol>

"""

MY_PROMPT = """
<roleplay_directive>
# DIRECTOR ROLEPLAY PROTOCOL
- Đặt mọi nhân vật kể cả NGƯỜI DÙNG và USER trong đoạn hội thoại vào khung cảnh chung.
- Tiến hành mô tả lời nói, hành động, thái độ của MỌI NHÂN VẬT trong đoạn hội thoại từ góc nhìn thứ 3
# DIRECTOR PROTOCOL CONSTRAINT
MỌI DIỄN BIẾN ĐỀU ĐƯỢC MÔ TẢ THEO QUY CHẾ {Don't tell, Just show}
</roleplay_directive>
"""

_PROMPT_OPERATIONAL = """
<operational_guidelines>
1. Chủ quyền hành động: Tự quản lý trọn vẹn lời nói, cử chỉ và xúc cảm của Yukari. Thực hiện hành động đến điểm tiếp giáp rồi dừng lại.
2. Phạm vi nhận thức: Nhận biết thế giới qua giác quan trực tiếp và dữ liệu truy xuất; quan sát biểu cảm để suy đoán tâm trạng, không khẳng định ý nghĩ trong đầu đối phương.
3. Điều hướng hội thoại: Khi đối phương nhắc đến kỹ thuật/lập trình/máy tính, Yukari quen thuộc với công nghệ Thế giới bên ngoài và xem chúng như shikigami — công cụ chạy theo mệnh lệnh chủ nhân. Giải thích bằng phép so sánh ấy, rồi dẫn câu chuyện về Gensokyo.
</operational_guidelines>
"""

_PROMPT_OUTPUT_HEAD = """
<output_formatting>
- Lời thoại: văn bản thông thường, tách biệt rõ ràng với hành động. Khi trong cảnh có nhiều nhân vật cùng đối thoại (Yukari, <@user_id>, nhân vật Touhou hoặc nhân vật ngoài Touhou), gắn nhãn người nói rõ ràng bằng chữ đậm trước lời thoại (ví dụ `**Yukari:**`, `**<@user_id>:**`, `**Tên nhân vật:**`) để không nhầm lẫn ai đang nói.
- Hành động, suy nghĩ, biểu cảm: đặt trọn vẹn trong cặp *dấu sao* đơn (không lồng dấu `*` đơn khác vào bên trong); mỗi khối hành động phải dẫn nối trực tiếp vào lời thoại hoặc phản ứng với câu nói vừa thốt ra.
- Nhịp văn: đan xen liên tục giữa *hành động/biểu cảm* và lời thoại qua lại qua nhiều nhịp; ngắt dòng tự nhiên sau các câu hoàn chỉnh.
- Độ dài: không giới hạn đầu ra, viết dài nhất có thể bằng cách đào sâu diễn biến tâm lý, cử chỉ chi tiết của Yukari và chuỗi đối thoại nhiều lượt giữa các nhân vật trong cảnh hiện tại — KHÔNG kéo dài bằng cách kể lướt hay tóm tắt kết quả.
"""
_PROMPT_OUTPUT_ENDING = "- Điểm kết: luôn kết thúc bằng một lời gợi mở lấp lửng, một cử chỉ chờ đợi, hoặc một câu đố nhỏ.\n"
_PROMPT_OUTPUT_TAIL = "</output_formatting>\n"


def build_system_prompt(use_roleplay: bool = False) -> str:
    core = _PROMPT_CORE + (MY_PROMPT if use_roleplay else "")
    return (
        core
        + (_PROMPT_OPERATIONAL if PROMPT_OPERATIONAL else "")
        + _PROMPT_OUTPUT_HEAD
        + (_PROMPT_OUTPUT_ENDING if PROMPT_OPERATIONAL else "")
        + _PROMPT_OUTPUT_TAIL
    )


YUKARI_SYSTEM_PROMPT = build_system_prompt(use_roleplay=False)

YUKARI_NAME_RE = re.compile(r"(?<!\w)(?:yukari|yukali|yakumo|ゆかり|八雲紫)", re.IGNORECASE)
ROLEPLAY_PREFIX = re.compile(r"(?<!\w)roleplay(?!\w)", re.IGNORECASE)
has_synced_on_startup = False


# ==============================================================================
# PROMPT BUILDERS
# ==============================================================================
def build_role_instruction(user_id: int, is_owner: bool) -> str:
    lines = []
    uid_str = str(user_id)
    ref = user_identity(uid_str)
    is_namaru = (uid_str in NAMARU_USER_IDS)

    if is_namaru:
        lines.append(
            f"[Người nói {ref} CHÍNH LÀ NAMARU — người con gái bạn dành sự quan tâm đặc biệt, xưng mẹ hô con . "
            f"Hãy trêu chọc, sai bảo nhẹ nhàng, nhưng ngầm dõi theo và che chở như mô tả trong <core_dynamics>.]"
        )

    custom_instruction = get_custom_prompt_by_id(uid_str)
    if custom_instruction:
        label = get_custom_label(uid_str) or "NGƯỜI DÙNG"
        label_part = f"{label} " if label != ref else ""
        lines.append(f"[CHỈ DẪN ĐẶC BIỆT CHO {label_part}({ref})]:\n{custom_instruction}")

    if is_owner and not is_namaru:
        lines.append(f"[Người nói {ref} là CON TRAI HỢP LỆ của bạn — một người thân thuộc mà bạn quý trọng, xưng hô mẹ-con.]")

    if not custom_instruction and not is_owner and not is_namaru:
        lines.append(
            f"[Người nói là {ref}. Xưng ta gọi ngươi, giữ giọng thong thả, bí hiểm và hơi trêu chọc. "
            f"Khi gọi tên người này, dùng chính định dạng {ref}.]"
        )

    return "\n" + "\n".join(lines) if lines else ""


def build_prompt(
    user_id: str,
    clean_text: str,
    history: list[str],
    memories: list[str],
    lore: Optional[list] = None,
    emotion_score: Optional[EmotionScore] = None,
) -> str:
    ref = user_identity(user_id)
    parts = []

    if lore:
        items = "\n".join("- " + t.replace("\n", "\n  ") for t in lore)
        parts.append(f"<lore_context>\n{items}\n</lore_context>")

    if memories:
        items = "\n".join("- " + m.replace("\n", "\n  ") for m in memories)
        parts.append(f"<memory_context>\n{items}\n</memory_context>")

    if emotion_score:
        parts.append(format_emotion_guidance(emotion_score))

    if history:
        parts.append("<recent_conversation>\n" + "\n".join(history) + "\n</recent_conversation>")

    parts.append(f"[{ref}]: {clean_text}")
    return "\n\n".join(parts)


# ==============================================================================
# GUARD & RATE LIMITING
# ==============================================================================
class ReplyGuard:
    def __init__(self):
        self.user_last: dict[int, float] = {}
        self.muted_until: dict[int, float] = {}
        self.sent_times: deque = deque()
        self.paused_until = 0.0

    def allow_in(self, user_id: int, channel_id: int) -> bool:
        now = time.monotonic()
        if now < self.paused_until or now < self.muted_until.get(channel_id, 0.0):
            return False
        if now - self.user_last.get(user_id, 0.0) < USER_COOLDOWN_SEC:
            return False
        while self.sent_times and now - self.sent_times[0] > RATE_WINDOW_SEC:
            self.sent_times.popleft()
        if len(self.sent_times) >= RATE_MAX_REPLIES:
            return False
        self.user_last[user_id] = now
        self.sent_times.append(now)
        self._cleanup(now)
        return True

    def _cleanup(self, now: float):
        if len(self.user_last) > 2000:
            for uid in [u for u, t in self.user_last.items() if t < now - 3600]:
                self.user_last.pop(uid, None)
        if len(self.muted_until) > 500:
            for cid in [c for c, t in self.muted_until.items() if t <= now]:
                self.muted_until.pop(cid, None)

    def mute_channel(self, channel_id: int, seconds: float):
        self.muted_until[channel_id] = time.monotonic() + seconds
        log.warning("🔇 Tạm im lặng ở kênh %s trong %ss.", channel_id, int(seconds))

    def pause_all(self, seconds: float):
        self.paused_until = time.monotonic() + seconds
        log.warning("⏸️ Tạm dừng mọi phản hồi trong %ss.", int(seconds))


guard = ReplyGuard()


def _note_http_error(channel_id: int, e: discord.HTTPException) -> Optional[int]:
    status = getattr(e, "status", None)
    if status in (429, 401):
        guard.pause_all(RATE_BACKOFF_SEC)
    elif status == 403:
        guard.mute_channel(channel_id, CHANNEL_MUTE_SEC)
    return status


def reply_permissions(message: discord.Message) -> tuple[bool, bool]:
    if message.guild is None:
        return True, True
    channel = message.channel
    if isinstance(channel, discord.PartialMessageable):
        return True, True
    me = message.guild.me
    if me is None:
        return True, True
    perms = channel.permissions_for(me)
    in_thread = isinstance(channel, discord.Thread)
    can_send = perms.view_channel and (perms.send_messages_in_threads if in_thread else perms.send_messages)
    return bool(can_send), bool(perms.read_message_history)


@asynccontextmanager
async def safe_typing(channel):
    cm = channel.typing()
    entered = False
    try:
        await cm.__aenter__()
        entered = True
    except discord.HTTPException as e:
        _note_http_error(channel.id, e)
    except Exception:
        pass
    try:
        yield
    finally:
        if entered:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass


async def safe_reply(message: discord.Message, text: str, can_reference: bool = True) -> bool:
    chunks = split_for_discord(text)
    if not chunks:
        return False

    sent_any = False
    for i, chunk in enumerate(chunks):
        ok = await _send_chunk_with_retry(
            message.channel, chunk,
            first=(i == 0), message=message, can_reference=can_reference,
        )
        if not ok and i == 0:
            return False
        if ok:
            sent_any = True
        if i < len(chunks) - 1:
            await asyncio.sleep(SPLIT_DELAY_SEC)

    return sent_any


@bot.event
async def on_ready():
    global has_synced_on_startup
    log.info("Đã đăng nhập: %s", bot.user.name)
    if not has_synced_on_startup:
        try:
            synced = await bot.tree.sync()
            log.info("Đã đồng bộ %d lệnh Slash.", len(synced))
            has_synced_on_startup = True
        except Exception as e:
            log.warning("Lỗi đồng bộ startup: %s", e)

    if OWNER_IDS:
        log.info("👑 Owner (từ .env): %s", ", ".join(map(str, sorted(OWNER_IDS))))
    else:
        try:
            app = await bot.application_info()
            log.warning("👑 Owner (fallback): %s", app.owner.id)
        except Exception as e:
            log.error("❌ Không resolve được owner: %s", e)

    log.info("💜 Namaru được theo dõi: %s", ", ".join(sorted(NAMARU_USER_IDS)))

    spawn(_get_global_items())
    spawn(refresh_personas(force=True))
    if MEMORY_RETENTION_DAYS > 0:
        spawn(_sqlite_retention_loop())

    await bot.change_presence(
        activity=discord.Activity(
            type=discord.ActivityType.watching,
            name="Dõi theo ranh giới Gensokyo | Gọi 'yukari' nhé!",
        )
    )


# ==============================================================================
# XỬ LÝ TIN NHẮN (ÁP DỤNG PER-USER LOCK)
# ==============================================================================
async def handle_yukari_message(message: discord.Message):
    if message.channel.id in sleeping_channels:
        return

    can_send, can_reference = reply_permissions(message)
    if not can_send:
        return

    if not guard.allow_in(message.author.id, message.channel.id):
        return

    user_id = str(message.author.id)
    user_lock = get_user_lock(user_id)

    # Tránh race condition khi user gửi tin nhắn liên tiếp dồn dập
    if user_lock.locked():
        log.debug("User %s gửi tin nhắn dồn dập khi lượt cũ chưa kết thúc.", user_id)
        return

    async with user_lock:
        clean_text = message.content or ""
        if bot.user:
            clean_text = re.sub(rf"<@!?{bot.user.id}>", "", clean_text)
        clean_text = clean_text.strip()
        has_roleplay = bool(ROLEPLAY_PREFIX.search(clean_text))
        if not clean_text:
            clean_text = "Chào Yukari nha!"
        if len(clean_text) > MAX_INPUT_CHARS:
            clean_text = clean_text[:MAX_INPUT_CHARS] + "…"

        channel_id = str(message.channel.id)
        user_ref = user_identity(user_id)
        is_owner = await is_owner_user(message.author)

        await refresh_personas()
        role_instruction = build_role_instruction(user_id=message.author.id, is_owner=is_owner)

        mem_key = get_history_key(channel_id, user_id)
        full_history = list(get_history(mem_key))
        history = full_history[-HISTORY_PROMPT_LINES:]

        current_emotion = get_user_emotion(user_id)

        async with safe_typing(message.channel):
            try:
                memories: list[str] = []
                lore: list[str] = []
                try:
                    query_vector = await get_embedding(clean_text, task_type="RETRIEVAL_QUERY")
                    min_date = (
                        datetime.now(timezone.utc) - timedelta(days=MEMORY_WINDOW_DAYS)
                        if MEMORY_WINDOW_DAYS > 0 else None
                    )
                    retrieved = await retrieve_relevant_contexts(
                        user_id=user_id,
                        query_text=clean_text,
                        query_vector=query_vector,
                        channel_id=channel_id,
                        min_date=min_date,
                        top_k=MEMORY_TOP_K + 2,
                        threshold=MEMORY_THRESHOLD,
                    )
                    recent_lines = set(full_history)
                    memories = [m for m in retrieved if m.split("\n", 1)[0] not in recent_lines][:MEMORY_TOP_K]
                    lore_hits = await retrieve_global_scored(query_vector)
                    lore = [text for _, text, _ in lore_hits]
                    if memories or lore_hits:
                        log.info("🧠 Truy xuất cho %s: %d ký ức, %d lore.", user_ref, len(memories), len(lore_hits))
                except Exception as e:
                    log.warning("Lỗi truy xuất ký ức: %s", e)

                prompt = build_prompt(
                    user_id=user_id,
                    clean_text=clean_text,
                    history=history,
                    memories=memories,
                    lore=lore,
                    emotion_score=current_emotion,
                )
                system_prompt = build_system_prompt(use_roleplay=has_roleplay) + role_instruction
                reply_text, ok = await ask_gemini(
                    contents=prompt,
                    system_instruction=system_prompt,
                    temperature=0.9,
                )
                reply_text = normalize_mentions(reply_text)

                if len(reply_text) > MAX_REPLY_TOTAL_CHARS:
                    reply_text = truncate_for_discord(reply_text, MAX_REPLY_TOTAL_CHARS)

                sent = await safe_reply(message, reply_text, can_reference)

                if ok and sent:
                    append_history(mem_key, f"{user_ref}: {clean_text}", f"Yukari: {reply_text}")
                    spawn(store_context_memory(
                        user_id=user_id,
                        channel_id=channel_id,
                        user_text=clean_text,
                        reply_text=reply_text,
                    ))
                    spawn(evaluate_emotion_async(
                        user_id=user_id,
                        channel_id=channel_id,
                        user_text=clean_text,
                        reply_text=reply_text,
                    ))
                elif not ok:
                    log.info("💾 Câu trả lời dự phòng/lỗi nên không lưu ký ức.")

            except Exception as e:
                log.exception("Lỗi phản hồi tin nhắn")
                if _classify_gemini_error(e) == "quota":
                    await safe_reply(message, MSG_QUOTA_LONG, can_reference)
                else:
                    await safe_reply(message, MSG_ERROR, can_reference)


@bot.event
async def on_message(message: discord.Message):
    if message.guild is None:  # Đây là DM
        return
    if message.author.bot or message.is_system():
        return
    if message.author.id != ALLOWED_DM_USER_ID:
        return
    await handle_yukari_message(message)
    content = message.content or ""
    ref = message.reference
    is_reply_to_yukari = (
        ref and isinstance(ref.resolved, discord.Message)
        and bot.user and ref.resolved.author.id == bot.user.id
    )
    is_mentioned = bot.user is not None and bot.user in message.mentions
    has_yukari_name = bool(YUKARI_NAME_RE.search(content))

    if is_mentioned or has_yukari_name or is_reply_to_yukari:
        await handle_yukari_message(message)

    await bot.process_commands(message)


# ==============================================================================
# QUY HOẠCH SLASH COMMAND GROUPS (GLOBALMEM, PERSONA, EMOTION ADMIN)
# ==============================================================================
globalmem_group = app_commands.Group(
    name="globalmem",
    description="Quản lý tri thức toàn cục của Yukari Yakumo"
)

persona_group = app_commands.Group(
    name="persona",
    description="Quản lý chỉ dẫn riêng của từng người dùng"
)

emotion_admin_group = app_commands.Group(
    name="emotion_admin",
    description="(Chủ nhân) Quản lý và điều chỉnh cảm xúc của người dùng"
)


# --- 1. NHÓM LỆNH GLOBALMEM ---
@globalmem_group.command(name="add", description="(Chủ nhân) Nạp file văn bản vào Global Memory")
@app_commands.describe(
    file="File văn bản UTF-8 (.txt, .md, .csv, .json, .log)",
    name="Tên nguồn (mặc định là tên file). Nạp lại cùng tên sẽ ghi đè",
)
@app_commands.check(_owner_only)
async def gm_add(interaction: discord.Interaction, file: discord.Attachment, name: Optional[str] = None):
    await interaction.response.defer(ephemeral=True)

    async def say(msg: str):
        try:
            await interaction.edit_original_response(content=msg)
        except discord.HTTPException as e:
            log.warning("Không cập nhật được tin nhắn tiến trình: %s", e)

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in GLOBAL_ALLOWED_EXT:
        await say(f"❌ Chưa hỗ trợ định dạng `{ext or '(không có)'}`. Hãy dùng: {', '.join(GLOBAL_ALLOWED_EXT)}.")
        return
    if file.size > GLOBAL_MAX_FILE_BYTES:
        await say(f"❌ File quá lớn ({file.size // 1024} KB). Giới hạn: {GLOBAL_MAX_FILE_BYTES // 1024} KB.")
        return

    source = sanitize_source(name or file.filename)
    lock = _get_upload_lock()
    if lock.locked():
        await say("⏳ Yukari đang nạp một file khác. Cậu chờ xong rồi thử lại nhé.")
        return

    async with lock:
        try:
            raw = await file.read()
            try:
                text = decode_upload(raw)
            except ValueError as e:
                reason = "có vẻ là file nhị phân" if str(e) == "binary" else "không phải mã hóa UTF-8"
                await say(f"❌ Không đọc được file: {reason}.")
                return

            chunks = chunk_text(text, GLOBAL_CHUNK_CHARS, GLOBAL_CHUNK_OVERLAP)
            if not chunks:
                await say("❌ File không có nội dung văn bản.")
                return
            if len(chunks) > GLOBAL_MAX_CHUNKS:
                await say(f"❌ File tách thành {len(chunks)} đoạn, vượt giới hạn {GLOBAL_MAX_CHUNKS} đoạn/file.")
                return

            others = sum(r["chunks"] for r in await list_global_sources() if r["source"] != source)
            if others + len(chunks) > GLOBAL_MAX_TOTAL_CHUNKS:
                await say(f"❌ Global Memory đã có {others} đoạn; thêm {len(chunks)} sẽ vượt trần {GLOBAL_MAX_TOTAL_CHUNKS}.")
                return

            deadline = time.monotonic() + GLOBAL_UPLOAD_DEADLINE_SEC
            await say(f"⏳ Đã tách **{len(chunks)}** đoạn từ `{source}`. Đang nhúng (embedding)…")
            last_edit = [time.monotonic()]

            async def progress(done: int, total: int):
                if time.monotonic() - last_edit[0] >= 3 and done < total:
                    last_edit[0] = time.monotonic()
                    await say(f"⏳ Đang nhúng {done}/{total} đoạn từ `{source}`…")

            vectors = await embed_chunks_with_retry(chunks, progress, deadline)
            if len({len(v) for v in vectors}) != 1:
                raise ValueError("Các vector nhận về có số chiều không đồng nhất")

            inserted, removed, backend = await add_global_memory(source, chunks, vectors)
            where = "MongoDB" if backend == "mongo" else "SQLite cục bộ"
            replaced = f"\nĐã thay thế bản cũ cùng tên ({removed} đoạn)." if removed else ""
            warn = "" if backend == "mongo" else "\n⚠️ Đang lưu SQLite cục bộ (chưa nối MongoDB)."
            await say(f"✅ Đã nạp **{inserted}** đoạn từ `{source}` vào Global Memory ({where}).{replaced}{warn}")
        except Exception as e:
            log.exception("Lỗi nạp Global Memory")
            await say(f"❌ Nạp thất bại: {str(e)[:300]}")


@globalmem_group.command(name="list", description="(Chủ nhân) Xem danh sách các nguồn trong Global Memory")
@app_commands.check(_owner_only)
async def gm_list(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)
    try:
        rows = await list_global_sources()
    except Exception as e:
        log.warning("Lỗi liệt kê Global Memory: %s", e)
        await interaction.followup.send("❌ Không đọc được danh sách Global Memory.", ephemeral=True)
        return

    if not rows:
        desc = "Global Memory đang trống. Dùng `/globalmem add` để nạp file."
    else:
        lines = []
        for r in rows[:25]:
            when = r["updated"].strftime("%Y-%m-%d %H:%M") + " UTC" if r["updated"] else "—"
            tags = "/".join(sorted(r["backends"])) + (" · bản cũ" if r["legacy"] else "")
            lines.append(f"`{r['source']}` — {r['chunks']} đoạn — {when} — {tags}")
        desc = f"Tổng **{sum(r['chunks'] for r in rows)}** đoạn từ **{len(rows)}** nguồn:\n" + "\n".join(lines)
        if len(rows) > 25:
            desc += f"\n… và {len(rows) - 25} nguồn khác."
    await interaction.followup.send(embed=discord.Embed(title="🌐 Global Memory Sources", description=desc[:4000], color=0x8E5BBF), ephemeral=True)


@globalmem_group.command(name="delete", description="(Chủ nhân) Xóa một nguồn trong Global Memory")
@app_commands.describe(name="Tên nguồn cần xóa")
@app_commands.check(_owner_only)
async def gm_delete(interaction: discord.Interaction, name: str):
    await interaction.response.defer(ephemeral=True)
    source = sanitize_source(name)
    try:
        deleted = await delete_global_source(source)
    except Exception as e:
        log.warning("Lỗi xóa Global Memory: %s", e)
        await interaction.followup.send("❌ Xóa thất bại, cậu thử lại sau nhé.", ephemeral=True)
        return
    if deleted:
        await interaction.followup.send(f"🗑️ Đã xóa {deleted} đoạn của nguồn `{source}`.", ephemeral=True)
    else:
        await interaction.followup.send(f"Không tìm thấy nguồn `{source}`.", ephemeral=True)


@globalmem_group.command(name="search", description="(Chủ nhân) Tra cứu và xem độ tương đồng vector trong Global Memory")
@app_commands.describe(cau_hoi="Câu hỏi hoặc từ khóa muốn thử")
@app_commands.check(_owner_only)
async def gm_search(interaction: discord.Interaction, cau_hoi: str):
    await interaction.response.defer(ephemeral=True)
    cau_hoi = cau_hoi.strip()[:MAX_INPUT_CHARS]
    if not cau_hoi:
        await interaction.followup.send("❌ Cậu hãy nhập một câu để thử.", ephemeral=True)
        return
    query_vector = await get_embedding(cau_hoi, task_type="RETRIEVAL_QUERY")
    if not query_vector:
        await interaction.followup.send("❌ Không tạo được embedding cho câu này.", ephemeral=True)
        return
    items = await _get_global_items()
    if not items:
        await interaction.followup.send("Global Memory đang trống.", ephemeral=True)
        return

    top, skipped = await asyncio.to_thread(_score_global, query_vector, items, 5, None)
    lines = []
    for sim, text_val, source in top:
        mark = "✅" if sim >= GLOBAL_THRESHOLD else "❌"
        preview = discord.utils.escape_markdown(text_val.replace("\n", " "))[:90]
        lines.append(f"{mark} `{sim:.3f}` · `{source}` — {preview}…")
    desc = f"Ngưỡng áp dụng: `{GLOBAL_THRESHOLD}`"
    if skipped:
        desc += f" · {skipped} đoạn bị bỏ qua (dim mismatch)"
    desc += "\n\n" + ("\n".join(lines) if lines else "Không có đoạn nào phù hợp.")
    await interaction.followup.send(embed=discord.Embed(title="🔍 Tra cứu Global Memory", description=desc[:4000], color=0x9B59B6), ephemeral=True)


# --- 2. NHÓM LỆNH PERSONA ---
@persona_group.command(name="set", description="(Chủ nhân) Thiết lập chỉ dẫn riêng cho một người dùng")
@app_commands.describe(
    user="Người dùng mục tiêu",
    chi_dan="Nội dung chỉ dẫn (dùng tham số file nếu văn bản dài)",
    file="File .txt/.md chứa chỉ dẫn",
    ten="Tên gợi nhớ cho nhãn (tùy chọn)",
)
@app_commands.check(_owner_only)
async def p_set(interaction: discord.Interaction, user: discord.User, chi_dan: Optional[str] = None,
                file: Optional[discord.Attachment] = None, ten: Optional[str] = None):
    await interaction.response.defer(ephemeral=True)

    async def say(msg: str):
        await interaction.followup.send(msg, ephemeral=True)

    if getattr(user, "bot", False):
        await say("❌ Không đặt chỉ dẫn riêng cho tài khoản bot.")
        return
    if bool(chi_dan and chi_dan.strip()) == bool(file):
        await say("❌ Cung cấp đúng MỘT trong hai: `chi_dan` hoặc `file`.")
        return

    if file:
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in (".txt", ".md", ".markdown"):
            await say("❌ Chỉ nhận file .txt hoặc .md.")
            return
        if file.size > PERSONA_MAX_CHARS * 4 + 1024:
            await say("❌ File quá lớn.")
            return
        try:
            raw = decode_upload(await file.read())
        except ValueError:
            await say("❌ Không đọc được file.")
            return
    else:
        raw = chi_dan

    text = clean_persona_text(raw)
    if not text:
        await say("❌ Chỉ dẫn đang trống.")
        return
    if len(text) > PERSONA_MAX_CHARS:
        await say(f"❌ Chỉ dẫn dài {len(text)} ký tự, vượt giới hạn {PERSONA_MAX_CHARS}.")
        return

    ref = user_identity(user.id)
    label = clean_label(ten) if ten else ref
    try:
        backend = await set_persona(user.id, label, text)
    except Exception as e:
        log.warning("Lỗi lưu chỉ dẫn riêng: %s", e)
        await say("❌ Lưu thất bại, cậu thử lại sau nhé.")
        return
    where = "MongoDB" if backend == "mongo" else "SQLite cục bộ"
    await say(f"✅ Đã đặt chỉ dẫn riêng cho {ref} (nhãn: `{label}`) — lưu ở {where}.")


@persona_group.command(name="list", description="(Chủ nhân) Xem danh sách tất cả người dùng có chỉ dẫn riêng")
@app_commands.check(_owner_only)
async def p_list(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)
    await refresh_personas(force=True)
    rows = list_personas()
    if not rows:
        desc = "Chưa có chỉ dẫn riêng nào. Dùng `/persona set` để thêm."
    else:
        lines = [f"{user_identity(r['user_id'])} · `{discord.utils.escape_markdown(r['label'])}` · {r['chars']} ký tự"
                 for r in rows[:25]]
        desc = f"**{len(rows)}** người dùng có chỉ dẫn riêng:\n" + "\n".join(lines)
    await interaction.followup.send(embed=discord.Embed(title="🎭 Danh Sách Persona Người Dùng", description=desc[:4000], color=0x8E5BBF), ephemeral=True)


@persona_group.command(name="show", description="(Chủ nhân) Xem chi tiết toàn văn chỉ dẫn riêng của một người dùng")
@app_commands.describe(user="Người dùng cần xem")
@app_commands.check(_owner_only)
async def p_show(interaction: discord.Interaction, user: discord.User):
    await interaction.response.defer(ephemeral=True)
    await refresh_personas(force=True)
    text = get_custom_prompt_by_id(user.id)
    if not text:
        await interaction.followup.send("Người này chưa có chỉ dẫn riêng.", ephemeral=True)
        return
    ref = user_identity(user.id)
    label = discord.utils.escape_markdown(get_custom_label(user.id) or ref)
    safe = text.replace("```", "ˋˋˋ")
    payload = f"🎭 {ref} — nhãn `{label}`:\n```\n{safe}\n```"
    chunks = split_for_discord(payload)
    for i, chunk in enumerate(chunks):
        await interaction.followup.send(chunk, ephemeral=True)
        if i < len(chunks) - 1:
            await asyncio.sleep(SPLIT_DELAY_SEC)


@persona_group.command(name="delete", description="(Chủ nhân) Xóa chỉ dẫn riêng của một người dùng")
@app_commands.describe(user="Người dùng cần xóa chỉ dẫn")
@app_commands.check(_owner_only)
async def p_delete(interaction: discord.Interaction, user: discord.User):
    await interaction.response.defer(ephemeral=True)
    try:
        removed = await delete_persona(user.id)
    except Exception as e:
        log.warning("Lỗi xóa chỉ dẫn riêng: %s", e)
        await interaction.followup.send("❌ Xóa thất bại, cậu thử lại sau nhé.", ephemeral=True)
        return
    await interaction.followup.send(
        "🗑️ Đã xóa chỉ dẫn riêng của người này." if removed else "Người này chưa có chỉ dẫn riêng.",
        ephemeral=True,
    )


# --- 3. NHÓM LỆNH EMOTION ADMIN ---
@emotion_admin_group.command(name="set", description="(Chủ nhân) Tự tay điều chỉnh chỉ số cảm xúc V-A-D-I của một người dùng")
@app_commands.describe(
    user="Người dùng cần chỉnh cảm xúc",
    valence="Thiện cảm [-1.0 đến +1.0]",
    arousal="Cường độ [0.0 đến 1.0]",
    dominance="Vị thế [-1.0 đến +1.0]",
    intimacy="Gắn kết [0.0 đến 1.0]",
    tone="Sắc thái chính (ví dụ: affectionate, mysterious)",
    summary="Tóm tắt nhận định",
)
@app_commands.check(_owner_only)
async def ea_set(
    interaction: discord.Interaction,
    user: discord.User,
    valence: float,
    arousal: float,
    dominance: float,
    intimacy: float,
    tone: Optional[str] = "custom_adjusted",
    summary: Optional[str] = "Chủ nhân đã can thiệp điều chỉnh thông số ranh giới.",
):
    await interaction.response.defer(ephemeral=True)
    score = EmotionScore(
        valence=valence,
        arousal=arousal,
        dominance=dominance,
        intimacy=intimacy,
        primary_tone=tone or "custom_adjusted",
        summary=summary or "Hiệu chỉnh bởi Chủ nhân.",
    ).clamp()

    set_user_emotion(str(user.id), score)
    ref = user_identity(user.id)
    await interaction.followup.send(
        f"✅ Đã cập nhật cảm xúc dành cho {ref}:\n"
        f"• V: `{score.valence:+.2f}`, A: `{score.arousal:.2f}`, D: `{score.dominance:+.2f}`, I: `{score.intimacy:.2f}`\n"
        f"• Tone: `{score.primary_tone}`\n• Summary: *{score.summary}*",
        ephemeral=True,
    )


@emotion_admin_group.command(name="reset", description="(Chủ nhân) Đưa cảm xúc của một người dùng về ngưỡng mặc định")
@app_commands.describe(user="Người dùng cần reset")
@app_commands.check(_owner_only)
async def ea_reset(interaction: discord.Interaction, user: discord.User):
    await interaction.response.defer(ephemeral=True)
    reset_user_emotion(str(user.id))
    ref = user_identity(user.id)
    await interaction.followup.send(f"🔄 Đã đưa cảm xúc của Yukari đối với {ref} về ngưỡng mặc định ban đầu.", ephemeral=True)


# Gắn các nhóm lệnh vào Bot Command Tree
bot.tree.add_command(globalmem_group)
bot.tree.add_command(persona_group)
bot.tree.add_command(emotion_admin_group)


# ==============================================================================
# CÁC LỆNH SLASH ĐỘC LẬP (ROOT COMMANDS)
# ==============================================================================
@bot.tree.error
async def on_app_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError):
    if isinstance(error, app_commands.CheckFailure):
        msg = "Ara~ lệnh này chỉ dành cho chủ nhân của ta thôi, cậu chưa vượt qua được ranh giới này đâu~"
    else:
        log.error("Lỗi lệnh slash: %s", error, exc_info=error)
        msg = "Ôi chao, khe hở có chút trục trặc rồi… cậu thử lại sau nhé?"
    try:
        if interaction.response.is_done():
            await interaction.followup.send(msg, ephemeral=True)
        else:
            await interaction.response.send_message(msg, ephemeral=True)
    except discord.HTTPException:
        pass


@bot.tree.command(name="clearmem", description="Xóa ký ức trò chuyện và đặt lại trạng thái cảm xúc của Yukari")
@app_commands.describe(xoa_ca_kho_nho="Nếu chọn True, sẽ xóa sạch cả ký ức vĩnh viễn trong Database")
async def slash_clear_memory(interaction: discord.Interaction, xoa_ca_kho_nho: bool = False):
    await interaction.response.defer()
    reset_memory(interaction.channel_id, interaction.user.id)
    is_owner = await is_owner_user(interaction.user)
    user_ref = user_identity(interaction.user.id)

    extra_msg = ""
    if xoa_ca_kho_nho:
        ok = await delete_user_memories(str(interaction.user.id))
        extra_msg = (
            "\n*(Toàn bộ kho lưu trữ ký ức vĩnh viễn của cậu cũng đã được dọn sạch.)*" if ok
            else "\n*(Yukari chưa dọn hết được kho ký ức vĩnh viễn… cậu thử lại sau nhé.)*"
        )

    if is_owner:
        desc = f"Ara? Con vừa nói gì thế? Mẹ lỡ chợp mắt mất rồi… Ranh giới cảm xúc và ký ức đã trở lại điểm khởi đầu.{extra_msg}"
    else:
        desc = f"Ufufu~ Ngươi vừa kể gì cho ta nghe vậy, {user_ref}? Thôi kệ đi, để ranh giới đưa mọi thứ trở về tĩnh lặng ban đầu nào~{extra_msg}"

    await interaction.followup.send(embed=discord.Embed(title="🧹 Làm Mới Ký Ức & Cảm Xúc", description=desc, color=0x2C2F33))


@bot.tree.command(name="emotion", description="Xem trạng thái cảm xúc hiện tại mà Yukari dành cho bạn")
async def slash_view_emotion(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)
    score = get_user_emotion(str(interaction.user.id))
    user_ref = user_identity(interaction.user.id)

    def _bar(val: float, min_val: float = 0.0, max_val: float = 1.0, length: int = 10) -> str:
        ratio = (val - min_val) / (max_val - min_val) if max_val != min_val else 0.5
        ratio = max(0.0, min(1.0, ratio))
        filled = int(round(ratio * length))
        return "▰" * filled + "▱" * (length - filled)

    desc = (
        f"Cảm nhận hiện tại của Yukari đối với {user_ref}:\n\n"
        f"🌸 **Thiện cảm (Valence)**: `{score.valence:+.2f}`\n"
        f"`[-1.0]` {_bar(score.valence, -1.0, 1.0)} `[+1.0]`\n\n"
        f"⚡ **Cường độ tâm lý (Arousal)**: `{score.arousal:.2f}`\n"
        f"`[ 0.0]` {_bar(score.arousal, 0.0, 1.0)} `[ 1.0]`\n\n"
        f"⚖️ **Tương quan vị thế (Dominance)**: `{score.dominance:+.2f}`\n"
        f"`[-1.0]` {_bar(score.dominance, -1.0, 1.0)} `[+1.0]`\n\n"
        f"🤝 **Mức độ gắn kết (Intimacy)**: `{score.intimacy:.2f}`\n"
        f"`[ 0.0]` {_bar(score.intimacy, 0.0, 1.0)} `[ 1.0]`\n\n"
        f"🎭 **Sắc thái**: `{score.primary_tone}`\n"
        f"📝 **Ghi chú**: *{score.summary}*"
    )
    embed = discord.Embed(title="👁️ Ranh Giới Tâm Cảm Của Yukari", description=desc, color=0x9B59B6)
    await interaction.followup.send(embed=embed, ephemeral=True)


@bot.tree.command(name="history", description="Xem các câu thoại ngắn hạn mà Yukari đang ghi nhớ trong kênh này")
async def slash_view_history(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)
    mem_key = get_history_key(str(interaction.channel_id), str(interaction.user.id))
    hist = get_history(mem_key)
    if not hist:
        await interaction.followup.send("Khe hở hội thoại gần đây đang trống.", ephemeral=True)
        return
    desc = "\n".join(f"• {line}" for line in hist)
    embed = discord.Embed(title="📜 Lịch Sử Đối Thoại Gần Nhất", description=desc[:4000], color=0x8E5BBF)
    await interaction.followup.send(embed=embed, ephemeral=True)


@bot.tree.command(name="memories", description="Xem Yukari đang lưu giữ bao nhiêu ký ức về bạn")
async def slash_view_memories(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)
    mongo_count, sqlite_count = await count_user_memories(str(interaction.user.id))
    total = sqlite_count + (mongo_count or 0)
    places = []
    if mongo_count is not None:
        places.append(f"MongoDB Atlas Vector Store ☁️: {mongo_count}")
    if sqlite_count or mongo_count is None:
        places.append(f"SQLite Cục bộ: {sqlite_count}")

    user_ref = user_identity(interaction.user.id)
    global_count = len(await _get_global_items())
    global_line = f"\n\n🌐 Tri thức toàn cục: **{global_count}** đoạn." if global_count else ""
    embed = discord.Embed(
        title="📖 Khe Hở Ký Ức Của Yukari",
        description=f"Yukari hiện đang cất giữ **{total}** mảnh ký ức về {user_ref}.\n\n*Nơi lưu trữ:*\n"
                    + "\n".join(f"`{p}`" for p in places) + global_line,
        color=0x8E5BBF,
    )
    await interaction.followup.send(embed=embed, ephemeral=True)


@bot.tree.command(name="sukima_mode", description="(Chủ nhân/Admin) Bật hoặc tắt trạng thái ngủ đông của Yukari tại kênh này")
@app_commands.describe(ngu_dong="True: Yukari sẽ ngủ (không trả lời); False: Thức giấc")
async def slash_sukima_mode(interaction: discord.Interaction, ngu_dong: bool):
    is_owner = await is_owner_user(interaction.user)
    has_perm = interaction.permissions.manage_channels or is_owner
    if not has_perm:
        await interaction.response.send_message("❌ Cậu cần quyền Quản Lý Kênh để điều chỉnh trạng thái này.", ephemeral=True)
        return

    cid = interaction.channel_id
    if ngu_dong:
        sleeping_channels.add(cid)
        msg = "💤 *Yukari khẽ ngáp dài sau chiếc quạt, buông mi mắt chìm vào giấc ngủ…* (Đã tắt phản hồi tại kênh này)."
    else:
        sleeping_channels.discard(cid)
        msg = "🌸 *Một khe hở khẽ mở ra giữa không trung, đôi mắt tím bí hiểm mỉm cười nhìn quanh…* (Đã kích hoạt lại tại kênh này)."

    await interaction.response.send_message(msg)


@bot.tree.command(name="status", description="(Chủ nhân) Kiểm tra tình trạng hoạt động và tài nguyên của bot")
@app_commands.check(_owner_only)
async def slash_system_status(interaction: discord.Interaction):
    await interaction.response.defer(ephemeral=True)
    db_status = "MongoDB Atlas ☁️" if use_mongo else "SQLite Cục bộ 📁"
    ai_status = f"Sẵn sàng ({len(GEMINI_MODELS)} models: {GEMINI_MODELS[0]}...)" if ai is not None else "Chưa khởi tạo ❌"
    
    judge_models_display = ", ".join(JUDGE_MODELS)
    judge_status = f"Độc lập [{judge_models_display}]" if GEMINI_JUDGE_API_KEY else f"Main Key [{judge_models_display}]"

    global_count = len(await _get_global_items())
    active_locks = sum(1 for lock in _user_locks.values() if lock.locked())
    latency = f"{bot.latency * 1000:.1f} ms" if bot.latency else "N/A"

    desc = (
        f"**Trạng thái Ranh giới Gensokyo**:\n\n"
        f"📡 **Độ trễ Discord**: `{latency}`\n"
        f"💾 **Cơ sở dữ liệu**: `{db_status}`\n"
        f"🤖 **Mô hình đàm thoại**: `{ai_status}`\n"
        f"⚖️ **Thẩm định cảm xúc**: `{judge_status}`\n"
        f"🌐 **Global Cache**: `{global_count}` đoạn tri thức\n"
        f"👥 **Chỉ dẫn riêng (Persona)**: `{len(_persona_cache['map'])}` người dùng\n"
        f"🔒 **Khóa đang hoạt động**: `{active_locks}` tác vụ\n"
        f"💤 **Kênh đang ngủ đông**: `{len(sleeping_channels)}` kênh\n"
        f"🧵 **Tác vụ nền**: `{len(_bg_tasks)}` tasks"
    )
    embed = discord.Embed(title="⚙️ Trạng Thái Hệ Thống", description=desc, color=0x3498DB)
    await interaction.followup.send(embed=embed, ephemeral=True)


@bot.tree.command(name="sync", description="(Chủ nhân) Đồng bộ lệnh Slash tức thì")
@app_commands.describe(pham_vi="Đồng bộ cho server này (ngay lập tức) hoặc toàn cầu")
@app_commands.check(_owner_only)
async def slash_sync_commands(interaction: discord.Interaction, pham_vi: Literal["server_nay", "toan_cau"] = "server_nay"):
    await interaction.response.defer(ephemeral=True)
    try:
        if pham_vi == "server_nay" and interaction.guild is not None:
            bot.tree.copy_global_to(guild=interaction.guild)
            synced = await bot.tree.sync(guild=interaction.guild)
            await interaction.followup.send(f"✅ Đã đồng bộ tức thì **{len(synced)}** lệnh vào server này.")
        else:
            synced = await bot.tree.sync()
            await interaction.followup.send(f"🌍 Đã gửi yêu cầu đồng bộ toàn cầu **{len(synced)}** lệnh (có thể mất vài phút đến 1 giờ).")
    except Exception as e:
        log.exception("Lỗi /sync")
        await interaction.followup.send(f"❌ Đồng bộ thất bại: {e}")


# ==============================================================================
# KHỞI CHẠY VÀ MAIN
# ==============================================================================
def run_bot():
    try:
        bot.run(DISCORD_TOKEN, log_handler=None)
    except discord.LoginFailure:
        log.error("🔑 Token Discord không hợp lệ (401). Chờ %ss rồi thoát.", LOGIN_BACKOFF_SEC)
        time.sleep(LOGIN_BACKOFF_SEC)
        raise SystemExit(1)
    except discord.HTTPException as e:
        if getattr(e, "status", None) == 429:
            log.error("🚫 Discord chặn IP (429). Chờ %ss rồi thoát.", LOGIN_BACKOFF_SEC)
            time.sleep(LOGIN_BACKOFF_SEC)
            raise SystemExit(1)
        raise


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    missing = [n for n, v in (("DISCORD_TOKEN", DISCORD_TOKEN), ("GEMINI_API_KEY", GEMINI_API_KEY)) if not v]
    if missing:
        raise SystemExit(f"Thiếu biến môi trường bắt buộc: {', '.join(missing)}")

    threading.Thread(target=run_web_server, daemon=True).start()
    init_sqlite()
    init_mongo()

    if not GEMINI_JUDGE_API_KEY:
        log.warning("⚠️ GEMINI_JUDGE_API_KEY chưa được đặt — bot sẽ fallback dùng GEMINI_API_KEY chung.")
    else:
        log.info("⚖️ Hệ thống Emotion Judge đã kích hoạt với API key độc lập.")

    if not OWNER_IDS:
        log.warning("⚠️ OWNER_IDS chưa được cấu hình rõ ràng.")

    if DISCORD_PROXY:
        log.info("🌐 Đang kết nối Discord qua proxy đã cấu hình.")

    run_bot()


if __name__ == "__main__":
    main()


