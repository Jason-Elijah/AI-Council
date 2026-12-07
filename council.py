"""AI Council (upgraded)

Three AI "seats" draft an answer, critique each other, (optionally) rebut, and a judge
merges everything into one final answer. OpenRouter free models are the primary team;
Groq models are the automatic backup team.

Everything below the CONFIG section can be tuned without touching the logic. Most values
can also be overridden from your .env file (see the _env_int / os.environ.get calls).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import gradio as gr
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ddgs import DDGS

# =====================================================================================
# CONFIG
# =====================================================================================
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

USAGE_FILE = BASE_DIR / "usage.json"
CHATS_FILE = BASE_DIR / "chats.json"
LEGACY_CHAT_FILE = BASE_DIR / "chat_history.json"
EXPORT_DIR = BASE_DIR / "exports"
LOG_FILE = BASE_DIR / "council.log"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# Free-tier limits. These are ESTIMATES kept locally; your provider dashboards are the truth.
OPENROUTER_DAILY_LIMIT = _env_int("OPENROUTER_DAILY_LIMIT", 50)
GROQ_DAILY_LIMIT = _env_int("GROQ_DAILY_LIMIT", 1000)
SERPER_LIFETIME_LIMIT = _env_int("SERPER_LIFETIME_LIMIT", 2500)
CALLS_PER_DEBATE = 7  # 3 drafts + 3 critiques + 1 judge

# Timeouts (seconds). No hidden SDK retries (max_retries=0): we have our own backup team.
OPENROUTER_TIMEOUT = _env_float("OPENROUTER_TIMEOUT", 60.0)
GROQ_TIMEOUT = _env_float("GROQ_TIMEOUT", 45.0)
SEARCH_TIMEOUT = 10

# Size caps keep prompts inside free-tier token-per-minute limits.
MAX_FILE_CHARS = _env_int("MAX_FILE_CHARS", 8000)      # total attachment text per message
MAX_DRAFT_CHARS = _env_int("MAX_DRAFT_CHARS", 6000)    # a draft shown to critics / judge
MAX_CRITIQUE_CHARS = 4000
MAX_SAVED_FILE_CHARS = 4000                            # per file remembered for follow-ups
MAX_SAVED_FILES = 3

# Search
SEARCH_QUERY_MAX_CHARS = 200
SEARCH_CACHE_TTL = 3600  # seconds
SKIP_SEARCH_PHRASES = {"hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "yes", "no", "cool"}

# Circuit breaker: after N failures in a row, skip a primary model for a while.
BREAKER_THRESHOLD = 2
BREAKER_COOLDOWN = 300  # seconds

MODE_FULL = "Full 3-AI Council (7 Calls/Msg)"
MODE_DEEP = "Deep Debate (10 Calls/Msg - adds rebuttals)"
MODE_QUICK = "Quick Mode (1 Call/Msg - Saves Quota)"

DELETE_LABEL = "Delete Current Chat"
DELETE_CONFIRM_LABEL = "Click again to confirm delete"

# =====================================================================================
# LOGGING  (errors used to be swallowed silently - now they go to the console + council.log)
# =====================================================================================
logger = logging.getLogger("ai_council")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    logger.propagate = False
    _fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    _console = logging.StreamHandler()
    _console.setFormatter(_fmt)
    logger.addHandler(_console)
    try:
        _file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        _file_handler.setFormatter(_fmt)
        logger.addHandler(_file_handler)
    except OSError:
        pass

# =====================================================================================
# API CLIENTS
# =====================================================================================
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
SERPER_KEY = os.environ.get("SERPER_API_KEY", "").strip()

openrouter_client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_KEY or "missing",
    default_headers={"HTTP-Referer": "http://localhost:7860", "X-Title": "AI-Council"},
    max_retries=0,
)

groq_client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_KEY or "missing",
    max_retries=0,
)


# =====================================================================================
# THE COUNCIL SEATS  (override any model from .env, e.g. SEAT1_MODEL=...  SEAT1_BACKUP=...)
# =====================================================================================
@dataclass(frozen=True)
class Seat:
    key: str
    label: str
    primary: str          # OpenRouter free model
    backup: str           # Groq model used when the primary fails
    draft_prompt: str
    critique_prompt: str


SEATS = [
    Seat(
        key="Seat 1",
        label="The Practical Architect",
        primary=os.environ.get("SEAT1_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        backup=os.environ.get("SEAT1_BACKUP", "openai/gpt-oss-120b"),
        draft_prompt="You are Seat 1 (The Practical Architect). Deliver a clear, well-structured, actionable answer.",
        critique_prompt="Critique the other seats' drafts. Point out missing practical steps, blind spots, or unclear explanations.",
    ),
    Seat(
        key="Seat 2",
        label="The Ruthless Skeptic & Coder",
        primary=os.environ.get("SEAT2_MODEL", "particle-ai/particle-1:free"),
        backup=os.environ.get("SEAT2_BACKUP", "qwen/qwen3.8-27b"),
        draft_prompt="You are Seat 2 (The Ruthless Skeptic & Coder). Deliver a deeply analytical, step-by-step, fact-checked answer.",
        critique_prompt="Ruthlessly fact-check the other seats' drafts. Catch logical flaws, code bugs, or unsupported claims.",
    ),
    Seat(
        key="Seat 3",
        label="The Holistic Synthesizer",
        primary=os.environ.get("SEAT3_MODEL", "google/gemma-4-31b-it:free"),
        backup=os.environ.get("SEAT3_BACKUP", "openai/gpt-oss-20b"),
        draft_prompt="You are Seat 3 (The Holistic Synthesizer). Connect big-picture context, edge cases, and trade-offs.",
        critique_prompt="Critique the other seats' drafts for missed edge cases, broader context, or important caveats.",
    ),
]
SEAT_BY_KEY = {s.key: s for s in SEATS}

QUICK_SYSTEM = (
    "You are a helpful, accurate AI assistant. "
    "Use any attached files, conversation history, or web context provided."
)

NOTES_MARKER = "---COUNCIL-NOTES---"
JUDGE_SYSTEM = (
    "You are the Final Judge of a 3-AI Council. Merge the drafts, critiques and rebuttals into the single "
    "best, cleanest final answer for the user. Resolve disagreements, use any web or file context provided "
    "to verify claims, and never mention the council or the debate inside the answer itself. "
    f"After the answer, put a line containing exactly {NOTES_MARKER} and then 2-4 short bullets on where "
    "the seats agreed and where they disagreed."
)


# =====================================================================================
# SAFE FILE WRITES
# =====================================================================================
def _atomic_write(path: Path, text: str) -> None:
    """Write to a temp file, then swap it in. A crash mid-write can no longer corrupt the real file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _short(err: BaseException, limit: int = 300) -> str:
    return " ".join(str(err).split())[:limit] or err.__class__.__name__


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# =====================================================================================
# MULTI-CHAT STORAGE
#  - every read-modify-write goes through update_chats() under a lock, so a long debate can
#    no longer overwrite a chat you created/deleted while it was running
#  - a corrupt chats.json is backed up instead of being silently replaced
# =====================================================================================
CHATS_LOCK = threading.RLock()
VIEWING = {"id": None}  # which chat the (single, local) user is looking at right now


def _new_chat_id(store: dict) -> str:
    while True:
        cid = uuid.uuid4().hex[:8]
        if cid not in store:
            return cid


def _blank_chat() -> dict:
    return {"title": "New Chat", "messages": [], "files": [], "updated": _now_iso()}


def _title_from(text: str) -> str:
    flat = " ".join((text or "").split())
    return (flat[:38] + ("..." if len(flat) > 38 else "")) or "New Chat"


def _read_store() -> Optional[dict]:
    """Return saved chats, or None if the file is missing or unreadable (unreadable files are backed up)."""
    if not CHATS_FILE.exists():
        return None
    try:
        data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("chats.json is not a JSON object")
        return data
    except Exception as err:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = CHATS_FILE.with_name(f"chats.corrupt-{stamp}.json")
        try:
            shutil.copy2(CHATS_FILE, backup)
            logger.error("chats.json was unreadable (%s). Backed it up as %s and started fresh.", err, backup.name)
        except OSError as copy_err:
            logger.error("chats.json was unreadable (%s) and the backup also failed (%s).", err, copy_err)
        return None


def _migrate_legacy() -> dict:
    """First run: pull in the old single-chat chat_history.json if it exists, else start blank."""
    chat = _blank_chat()
    if LEGACY_CHAT_FILE.exists():
        try:
            old = json.loads(LEGACY_CHAT_FILE.read_text(encoding="utf-8"))
            if isinstance(old, list) and old:
                chat["messages"] = old
                first_user = next((m.get("content", "") for m in old if m.get("role") == "user"), "Previous Chat")
                chat["title"] = _title_from(first_user if isinstance(first_user, str) else "Previous Chat")
        except Exception as err:
            logger.warning("Could not migrate legacy chat_history.json: %s", err)
    store: dict = {}
    store[_new_chat_id(store)] = chat
    return store


def load_all_chats() -> dict:
    with CHATS_LOCK:
        store = _read_store()
        needs_save = False
        if store is None:
            store = _migrate_legacy()
            needs_save = True
        if not store:
            store[_new_chat_id(store)] = _blank_chat()
            needs_save = True
        for chat in store.values():
            if isinstance(chat, dict):
                for key, default in (("title", "New Chat"), ("messages", []), ("files", [])):
                    if key not in chat:
                        chat[key] = default
                        needs_save = True
        if needs_save:
            save_all_chats(store)
        return store


def save_all_chats(store: dict) -> bool:
    with CHATS_LOCK:
        try:
            _atomic_write(CHATS_FILE, json.dumps(store, indent=2, ensure_ascii=False))
            return True
        except Exception as err:
            logger.error("Could not save chats.json: %s", err)
            return False


def update_chats(fn: Callable[[dict], object]):
    """Load the freshest chats, apply fn(store), save, and return fn's result (all under one lock)."""
    with CHATS_LOCK:
        store = load_all_chats()
        result = fn(store)
        save_all_chats(store)
        return result


def get_dropdown_choices(store: dict) -> list:
    """[(label, chat_id), ...] with the most recently used chat first."""
    items = sorted(reversed(list(store.items())), key=lambda kv: kv[1].get("updated", ""), reverse=True)
    return [(f"{info.get('title', 'New Chat')} ({cid})", cid) for cid, info in items]


# =====================================================================================
# QUOTA TRACKING  (thread-safe; a failed write can no longer trigger a duplicate API call)
# =====================================================================================
USAGE_LOCK = threading.RLock()


def _write_usage(data: dict) -> None:
    try:
        _atomic_write(USAGE_FILE, json.dumps(data, indent=2))
    except Exception as err:
        logger.warning("Could not write usage.json: %s", err)


def get_usage() -> dict:
    with USAGE_LOCK:
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        data = {"date_utc": today_utc, "openrouter_calls": 0, "groq_calls": 0, "serper_used": 0}
        existed = USAGE_FILE.exists()
        if existed:
            try:
                loaded = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data.update(loaded)
            except Exception as err:
                logger.warning("usage.json unreadable (%s); counters restart from zero.", err)
        if data.get("date_utc") != today_utc:
            data["date_utc"] = today_utc
            data["openrouter_calls"] = 0
            data["groq_calls"] = 0
            _write_usage(data)
        elif not existed:
            _write_usage(data)
        return data


def record_usage(field: str, amount: int = 1) -> None:
    with USAGE_LOCK:
        data = get_usage()
        data[field] = int(data.get(field, 0)) + amount
        _write_usage(data)


def safe_record_usage(field: str) -> None:
    try:
        record_usage(field)
    except Exception as err:
        logger.warning("Could not record usage for %s: %s", field, err)


def openrouter_exhausted() -> bool:
    return get_usage().get("openrouter_calls", 0) >= OPENROUTER_DAILY_LIMIT


def serper_exhausted() -> bool:
    return get_usage().get("serper_used", 0) >= SERPER_LIFETIME_LIMIT


def format_quota_banner() -> str:
    u = get_usage()
    or_left = max(0, OPENROUTER_DAILY_LIMIT - u.get("openrouter_calls", 0))
    groq_left = max(0, GROQ_DAILY_LIMIT - u.get("groq_calls", 0))
    serper_left = max(0, SERPER_LIFETIME_LIMIT - u.get("serper_used", 0))

    if GROQ_KEY:
        groq_status = (
            f"**{groq_left:,} / {GROQ_DAILY_LIMIT:,}** calls left "
            f"(~{groq_left // CALLS_PER_DEBATE} backup debates)"
        )
    else:
        groq_status = "Not configured (`GROQ_API_KEY` missing)"

    return (
        "### Live Free Quota Tracker *(Resets daily at 8:00 AM SGT)*\n"
        f"- **Team 1 - OpenRouter (Primary):** **{or_left} / {OPENROUTER_DAILY_LIMIT}** calls left "
        f"(**~{or_left // CALLS_PER_DEBATE} full debates** remaining today)\n"
        f"- **Team 2 - Groq (Auto-Backup):** {groq_status}\n"
        f"- **Google Search (Serper):** **{serper_left:,} / {SERPER_LIFETIME_LIMIT:,}** lifetime free searches "
        "remaining *(then DuckDuckGo)*\n"
        "*Counters are local estimates; your provider dashboards are the source of truth.*"
    )


# =====================================================================================
# WEB SEARCH  (Serper/Google first, DuckDuckGo fallback)
#  - queries are cleaned and capped, short chit-chat is not searched
#  - the local Serper counter is checked BEFORE calling Serper
#  - results are cached for an hour so repeated questions cost nothing
#  - status/error notes are kept for the human; ONLY real results go to the AI models
# =====================================================================================
@dataclass
class SearchResult:
    context: str   # safe to show to the models ("" when nothing was found)
    note: str      # status / errors, shown to the human only
    source: str    # serper | duckduckgo | cache | failed | skipped | off


_SEARCH_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def clean_query(text: str) -> str:
    flat = " ".join((text or "").split())
    if len(flat) <= SEARCH_QUERY_MAX_CHARS:
        return flat
    cut = flat[:SEARCH_QUERY_MAX_CHARS].rsplit(" ", 1)[0]
    return cut or flat[:SEARCH_QUERY_MAX_CHARS]


def should_search(query: str) -> bool:
    bare = re.sub(r"[^\w\s]", "", query.lower()).strip()
    return len(bare) >= 6 and bare not in SKIP_SEARCH_PHRASES


def _format_serper(results: list) -> str:
    return "\n".join(
        f"- {r.get('title', 'No Title')}: {r.get('snippet', '')} ({r.get('link', '')})" for r in results
    )


def _serper_search(query: str) -> str:
    """Return formatted Serper results ('' if none). Raises on HTTP/network errors."""
    req = urllib.request.Request(
        "https://google.serper.dev/search",
        data=json.dumps({"q": query, "num": 5}).encode("utf-8"),
        headers={
            "X-API-KEY": SERPER_KEY,
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        },
    )
    with urllib.request.urlopen(req, timeout=SEARCH_TIMEOUT) as resp:
        body = resp.read().decode("utf-8")
    # A completed request is billed even when it returns no results, so count it now.
    safe_record_usage("serper_used")
    return _format_serper(json.loads(body).get("organic", []) or [])


def _ddg_search(query: str) -> str:
    results = DDGS().text(query, max_results=5) or []
    return "\n".join(
        f"- {r.get('title', 'No Title')}: {r.get('body', '')} ({r.get('href', '')})" for r in results
    )


def search_web(user_text: str) -> SearchResult:
    query = clean_query(user_text)
    if not should_search(query):
        return SearchResult("", "Skipped web search (message too short to be worth searching).", "skipped")

    cache_key = query.lower()
    with _CACHE_LOCK:
        hit = _SEARCH_CACHE.get(cache_key)
        if hit and time.monotonic() - hit[0] < SEARCH_CACHE_TTL:
            return SearchResult(hit[1].context, f"{hit[1].note} (cached, no credits used)", "cache")

    notes = []
    if not SERPER_KEY:
        notes.append("SERPER_API_KEY not set; used DuckDuckGo.")
    elif serper_exhausted():
        notes.append("Serper free credits used up (local counter); used DuckDuckGo.")
    else:
        try:
            formatted = _serper_search(query)
            if formatted:
                result = SearchResult(f"[Source: Google Search via Serper]\n{formatted}", f"Searched Google for: {query}", "serper")
                with _CACHE_LOCK:
                    _SEARCH_CACHE[cache_key] = (time.monotonic(), result)
                return result
            notes.append("Google returned no results; used DuckDuckGo.")
        except Exception as err:
            logger.warning("[Serper failed] %s", _short(err))
            notes.append(f"Google Search unavailable ({_short(err, 120)}); used DuckDuckGo.")

    try:
        formatted = _ddg_search(query)
        if formatted:
            result = SearchResult(
                f"[Source: DuckDuckGo Fallback]\n{formatted}",
                " ".join(notes + [f"Searched DuckDuckGo for: {query}"]),
                "duckduckgo",
            )
            with _CACHE_LOCK:
                _SEARCH_CACHE[cache_key] = (time.monotonic(), result)
            return result
        notes.append("DuckDuckGo found no results.")
    except Exception as err:
        logger.warning("[DuckDuckGo failed] %s", _short(err))
        notes.append(f"DuckDuckGo error ({_short(err, 120)}).")
    return SearchResult("", " ".join(notes), "failed")


# =====================================================================================
# ATTACHED FILES  (text/code, plus PDF and Word if pypdf / python-docx are installed)
# =====================================================================================
TEXT_EXTS = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".csv", ".tsv", ".html", ".htm",
    ".css", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".log", ".sql", ".java", ".c", ".h", ".cpp",
    ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".sh", ".bat", ".ps1", ".xml", ".kt", ".swift", ".r",
}
TEXT_NAMES = {"dockerfile", "makefile", "readme", "license", "requirements"}


def _file_path(f) -> str:
    """Gradio versions hand us a path string, a dict, or an object. Normalise to a path string."""
    if isinstance(f, dict):
        return str(f.get("path") or f.get("name") or "")
    for attr in ("path", "name"):
        value = getattr(f, attr, None)
        if isinstance(value, str) and value:
            return value
    return str(f)


def extract_file_text(path_str: str):
    """Return (text, warning). Exactly one of them is empty."""
    path = Path(path_str)
    ext = path.suffix.lower()
    try:
        if ext in TEXT_EXTS or (not ext and path.name.lower() in TEXT_NAMES):
            return path.read_text(encoding="utf-8", errors="ignore"), ""
        if ext == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                return "", f"{path.name}: install 'pypdf' to read PDFs"
            reader = PdfReader(str(path))
            return "\n".join((p.extract_text() or "") for p in reader.pages[:40]), ""
        if ext == ".docx":
            try:
                import docx
            except ImportError:
                return "", f"{path.name}: install 'python-docx' to read Word files"
            return "\n".join(p.text for p in docx.Document(str(path)).paragraphs), ""
        return "", f"{path.name}: unsupported file type ({ext or 'no extension'})"
    except Exception as err:
        return "", f"{path.name}: could not read ({_short(err, 120)})"


def build_file_context(files: list):
    """Return (prompt_text, warnings, saved_excerpts). Total prompt text is capped by MAX_FILE_CHARS."""
    parts, warnings, saved = [], [], []
    budget = MAX_FILE_CHARS
    for f in files:
        path = _file_path(f)
        name = Path(path).name if path else "file"
        text, warn = extract_file_text(path) if path else ("", f"{name}: could not locate the uploaded file")
        if not warn and not text.strip():
            warn = f"{name}: no readable text found (scanned or empty?)"
        if warn:
            warnings.append(warn)
            continue
        text = text.strip()
        saved.append({"name": name, "text": text[:MAX_SAVED_FILE_CHARS]})
        if budget <= 0:
            warnings.append(f"{name}: skipped (attachment size limit reached)")
            continue
        chunk = text[:budget]
        budget -= len(chunk)
        flag = " [truncated]" if len(text) > len(chunk) else ""
        parts.append(f"\n\n--- Attached File: {name}{flag} ---\n{chunk}")
    context = "".join(parts)
    if warnings:
        context += f"\n\n[Attachment notes: {'; '.join(warnings)}]"
    return context, warnings, saved


def saved_files_context(prior_files: list) -> str:
    """Excerpts of files attached earlier in this chat, so follow-up questions still make sense."""
    if not prior_files:
        return ""
    return "".join(
        f"\n\n--- Earlier Attachment (excerpt): {item.get('name', 'file')} ---\n{item.get('text', '')}"
        for item in prior_files[-MAX_SAVED_FILES:]
    )


def format_history(history: list) -> str:
    """Only formats messages inside the CURRENT active thread (last 4 turns)."""
    if not history:
        return ""
    lines = []
    for msg in history[-8:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content", "")
        if isinstance(content, str):
            clean_content = content.split("<details>")[0].strip()
            lines.append(f"{role}: {clean_content[:1500]}")
    return "\n".join(lines)


# =====================================================================================
# MODEL CALLS  (OpenRouter primary -> Groq backup, with logging, validation and a circuit breaker)
# =====================================================================================
@dataclass
class SeatReply:
    seat: str
    text: Optional[str]
    model: str
    backup: bool
    seconds: float
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return bool(self.text)


_BREAKER: dict = {}
_BREAKER_LOCK = threading.Lock()


def breaker_open(model: str) -> bool:
    with _BREAKER_LOCK:
        _, until = _BREAKER.get(model, (0, 0.0))
        return time.monotonic() < until


def breaker_record(model: str, ok: bool) -> None:
    with _BREAKER_LOCK:
        if ok:
            _BREAKER.pop(model, None)
            return
        fails, _ = _BREAKER.get(model, (0, 0.0))
        fails += 1
        until = time.monotonic() + BREAKER_COOLDOWN if fails >= BREAKER_THRESHOLD else 0.0
        _BREAKER[model] = (fails, until)


async def _chat(client: AsyncOpenAI, model: str, system_prompt: str, user_prompt: str, timeout: float) -> str:
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        timeout=timeout,
    )
    choices = getattr(response, "choices", None) or []
    text = ((choices[0].message.content if choices else "") or "").strip()
    if not text:
        # Reasoning models sometimes return nothing; raising here makes the backup team step in.
        raise ValueError("empty response from model")
    return text


async def call_seat(seat: Seat, system_prompt: str, user_prompt: str) -> SeatReply:
    """Ask one seat. Never raises: returns a SeatReply whose .ok is False if every provider failed."""
    started = time.monotonic()
    errors = []
    backup_available = bool(GROQ_KEY)

    skip_reason = None
    if not OPENROUTER_KEY:
        skip_reason = "no OPENROUTER_API_KEY set"
    elif backup_available and openrouter_exhausted():
        skip_reason = "daily OpenRouter quota used up"
    elif backup_available and breaker_open(seat.primary):
        skip_reason = "model failed repeatedly, cooling down"

    if skip_reason:
        errors.append(f"OpenRouter skipped ({skip_reason})")
        logger.info("[%s] skipping OpenRouter %s: %s", seat.key, seat.primary, skip_reason)
    else:
        try:
            text = await _chat(openrouter_client, seat.primary, system_prompt, user_prompt, OPENROUTER_TIMEOUT)
        except Exception as err:
            logger.warning("[OpenRouter failed] %s: %s", seat.primary, _short(err))
            breaker_record(seat.primary, ok=False)
            errors.append(f"OpenRouter {seat.primary}: {_short(err)}")
        else:
            breaker_record(seat.primary, ok=True)
            safe_record_usage("openrouter_calls")
            return SeatReply(seat.key, text, seat.primary, False, time.monotonic() - started)

    if backup_available:
        try:
            text = await _chat(groq_client, seat.backup, system_prompt, user_prompt, GROQ_TIMEOUT)
        except Exception as err:
            logger.warning("[Groq failed] %s: %s", seat.backup, _short(err))
            errors.append(f"Groq {seat.backup}: {_short(err)}")
        else:
            safe_record_usage("groq_calls")
            return SeatReply(seat.key, text, seat.backup, True, time.monotonic() - started)
    else:
        errors.append("no GROQ_API_KEY set, so there is no backup team")

    return SeatReply(seat.key, None, seat.primary, False, time.monotonic() - started, error=" | ".join(errors))


async def call_first_ok(seats: list, system_prompt: str, user_prompt: str) -> SeatReply:
    """Try seats in order until one answers (used for Quick Mode and for the judge)."""
    last = None
    for seat in seats:
        last = await call_seat(seat, system_prompt, user_prompt)
        if last.ok:
            return last
    return last


# =====================================================================================
# DEBATE HELPERS
# =====================================================================================
REBUTTAL_SYSTEM = (
    "You are {seat} ({label}). The other seats have critiqued the drafts. Concede what they got right, "
    "defend what you still believe is correct, and state your improved final position. Be concise."
)


def clip(text: Optional[str], limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "\n[...truncated...]"


def drafts_block(replies: list, exclude: Optional[str] = None) -> str:
    return "\n\n".join(
        f"{r.seat} Draft:\n{clip(r.text, MAX_DRAFT_CHARS)}" for r in replies if r.ok and r.seat != exclude
    )


def critiques_block(replies: list) -> str:
    return "\n\n".join(f"{r.seat} Critique:\n{clip(r.text, MAX_CRITIQUE_CHARS)}" for r in replies if r.ok)


def build_judge_prompt(request_text, memory_block, web_context, file_context, good, critiques, rebuttals) -> str:
    sections = [f"User Request: {request_text}"]
    context = clip(memory_block, 4000) + clip(web_context, 4000) + clip(file_context, 4000)
    if context.strip():
        sections.append("Context the council worked from:\n" + context.strip())
    for r in good:
        sections.append(f"--- {r.seat} Initial Answer ---\n{clip(r.text, MAX_DRAFT_CHARS)}")
    for r in critiques:
        if r.ok:
            sections.append(f"--- {r.seat} Critique ---\n{clip(r.text, MAX_CRITIQUE_CHARS)}")
    for r in rebuttals:
        if r.ok:
            sections.append(f"--- {r.seat} Rebuttal ---\n{clip(r.text, MAX_CRITIQUE_CHARS)}")
    sections.append(
        "Merge everything above into one definitive, accurate, well-structured final answer. "
        "Resolve all disagreements and incorporate the strongest corrections."
    )
    return "\n\n".join(sections)


def split_notes(text: str):
    if NOTES_MARKER in text:
        answer, notes = text.split(NOTES_MARKER, 1)
        return answer.strip(), notes.strip()
    return text.strip(), ""


def _label(seat_key: str) -> str:
    seat = SEAT_BY_KEY.get(seat_key)
    return f"{seat_key} ({seat.label})" if seat else seat_key


def reply_block(r: SeatReply) -> str:
    if r.ok:
        via = " via Groq backup" if r.backup else ""
        return f"**{_label(r.seat)}** - `{r.model}`{via} - {r.seconds:.1f}s\n\n{r.text}"
    return f"**{_label(r.seat)}** - failed: {r.error}"


def build_details(search, file_warnings, drafts, critiques, rebuttals, notes, timings) -> str:
    sep = "\n\n---\n\n"
    lines = ["<details>", "<summary><strong>View 3-AI Background Debate & Web Sources</strong></summary>", ""]
    if notes:
        lines += ["### Where the council agreed / disagreed", notes, "", "---"]
    lines += ["### Web Search", search.context or "(no web results were used)", "", f"*{search.note}*", "", "---"]
    if file_warnings:
        lines += ["### Attachment warnings"] + [f"- {w}" for w in file_warnings] + ["", "---"]
    lines += ["### 1. Initial Drafts", sep.join(reply_block(d) for d in drafts)]
    if critiques:
        lines += ["", "---", "### 2. Cross-Critiques", sep.join(reply_block(c) for c in critiques)]
    if rebuttals:
        lines += ["", "---", "### 3. Rebuttals", sep.join(reply_block(r) for r in rebuttals)]
    if timings:
        lines += ["", "*Timing: " + " | ".join(f"{k} {v:.1f}s" for k, v in timings.items()) + "*"]
    lines.append("</details>")
    return "\n".join(lines)


def _chat_view(chat_id: str, messages: list):
    """Only touch the chat window if the user is still looking at the chat this reply belongs to."""
    return messages if VIEWING["id"] == chat_id else gr.update()


# =====================================================================================
# MAIN HANDLER
# =====================================================================================
async def respond(message, active_chat_id, mode, use_web):
    if isinstance(message, str):
        message = {"text": message, "files": []}
    message = message or {}
    user_text = (message.get("text") or "").strip()
    files = message.get("files") or []

    if not user_text and not files:
        yield gr.update(), gr.update(), format_quota_banner(), gr.MultimodalTextbox(value=None)
        return

    names = [Path(_file_path(f)).name for f in files if _file_path(f)]
    attach_line = ("*Attached: " + ", ".join(names) + "*") if names else ""
    display_user_msg = f"{user_text}\n\n{attach_line}".strip() if attach_line else user_text
    title_source = user_text or ("Attached: " + ", ".join(names))
    request_text = user_text or "(No text message - please work from the attached file(s).)"

    def begin(store):
        cid_ = active_chat_id if active_chat_id in store else _new_chat_id(store)
        chat = store.setdefault(cid_, _blank_chat())
        if not chat["messages"]:
            chat["title"] = _title_from(title_source)
        chat["messages"].append({"role": "user", "content": display_user_msg})
        chat["updated"] = _now_iso()
        return cid_, list(chat["messages"]), list(chat.get("files", []))

    cid, history, prior_files = update_chats(begin)
    VIEWING["id"] = cid

    def status(text: str, first: bool = False):
        shown = _chat_view(cid, history + [{"role": "assistant", "content": text}])
        if first:
            dropdown = gr.Dropdown(choices=get_dropdown_choices(load_all_chats()), value=cid)
            box = gr.MultimodalTextbox(value=None)  # clear the box once; don't wipe what you type later
        else:
            dropdown, box = gr.update(), gr.update()
        return shown, dropdown, format_quota_banner(), box

    yield status("*Council is researching and debating...*", first=True)

    started = time.monotonic()
    output = ""
    try:
        # ---- attachments ----
        file_context, file_warnings = "", []
        if files:
            file_context, file_warnings, saved_files = await asyncio.to_thread(build_file_context, files)
            if saved_files:
                def keep_files(store):
                    chat = store.get(cid)
                    if chat is not None:
                        chat["files"] = (chat.get("files", []) + saved_files)[-MAX_SAVED_FILES:]
                update_chats(keep_files)
        else:
            file_context = saved_files_context(prior_files)

        # ---- web search ----
        search = SearchResult("", "Live web search turned off.", "off")
        if use_web and user_text:
            yield status("*Searching the web...*")
            search = await asyncio.to_thread(search_web, user_text)
        web_context = ""
        if search.context:
            web_context = f"\n\n--- Live Web Search Context ---\n{search.context}"
        elif search.source == "failed":
            web_context = (
                "\n\n[Live web search was attempted but returned nothing. Answer from your own knowledge "
                "and say if the information may be out of date.]"
            )

        memory_text = format_history(history[:-1])
        memory_block = f"--- Recent Conversation History ---\n{memory_text}\n\n" if memory_text else ""
        full_prompt = f"{memory_block}Current User Request:\n{request_text}{file_context}{web_context}"

        if mode.startswith("Quick"):
            # ---- quick mode: first healthy seat answers ----
            yield status("*Asking the first available seat...*")
            reply = await call_first_ok(SEATS, QUICK_SYSTEM, full_prompt)
            if reply.ok:
                via = " via Groq backup" if reply.backup else ""
                output = f"{reply.text}\n\n*Answered by `{reply.model}`{via} in {reply.seconds:.1f}s*"
            else:
                output = f"No model could answer right now.\n\n{reply.error}"
        else:
            # ---- council mode ----
            deep = mode.startswith("Deep")
            rounds = 4 if deep else 3
            timings: dict = {}

            yield status(f"*Round 1/{rounds}: three seats are drafting in parallel...*")
            t = time.monotonic()
            drafts = list(await asyncio.gather(*(call_seat(s, s.draft_prompt, full_prompt) for s in SEATS)))
            timings["drafts"] = time.monotonic() - t
            good = [d for d in drafts if d.ok]

            critiques, rebuttals, judge, notes = [], [], None, ""
            if len(good) >= 2:
                yield status(f"*Round 2/{rounds}: seats are critiquing each other...*")
                t = time.monotonic()
                critiques = list(await asyncio.gather(*(
                    call_seat(
                        SEAT_BY_KEY[d.seat],
                        SEAT_BY_KEY[d.seat].critique_prompt,
                        f"User Request:\n{full_prompt}\n\n{drafts_block(good, exclude=d.seat)}",
                    )
                    for d in good
                )))
                timings["critiques"] = time.monotonic() - t
                good_critiques = [c for c in critiques if c.ok]

                if deep and good_critiques:
                    yield status(f"*Round 3/{rounds}: seats are answering the critiques...*")
                    t = time.monotonic()
                    jobs = []
                    for d in good:
                        others = [c for c in good_critiques if c.seat != d.seat]
                        if not others:
                            continue
                        seat = SEAT_BY_KEY[d.seat]
                        prompt = (
                            f"User Request:\n{request_text}\n\nYour Draft:\n{clip(d.text, MAX_DRAFT_CHARS)}\n\n"
                            f"Critiques from the other seats:\n{critiques_block(others)}"
                        )
                        jobs.append(call_seat(seat, REBUTTAL_SYSTEM.format(seat=seat.key, label=seat.label), prompt))
                    rebuttals = list(await asyncio.gather(*jobs))
                    timings["rebuttals"] = time.monotonic() - t

                yield status(f"*Round {rounds}/{rounds}: the judge is writing the final answer...*")
                t = time.monotonic()
                judge_prompt = build_judge_prompt(
                    request_text, memory_block, web_context, file_context, good, critiques, rebuttals
                )
                start = (len(history) // 2) % len(SEATS)  # rotate who judges so no seat always grades itself
                judge = await call_first_ok(SEATS[start:] + SEATS[:start], JUDGE_SYSTEM, judge_prompt)
                timings["judge"] = time.monotonic() - t

            elapsed = time.monotonic() - started
            footer = ""
            if not good:
                final_answer = "The council couldn't reach any model right now.\n\n" + "\n".join(
                    f"- {d.seat}: {d.error}" for d in drafts
                )
            elif len(good) == 1:
                final_answer = (
                    f"{good[0].text}\n\n*Only {good[0].seat} could be reached, so there was no debate this time.*"
                )
            elif judge is not None and judge.ok:
                final_answer, notes = split_notes(judge.text)
                if not final_answer:
                    final_answer = judge.text.replace(NOTES_MARKER, "").strip()
                via = " via Groq backup" if judge.backup else ""
                footer = (
                    f"\n\n*Council: {len(good)}/{len(SEATS)} seats answered | judge {judge.seat} "
                    f"(`{judge.model}`{via}) | {elapsed:.0f}s*"
                )
            else:
                final_answer = (
                    f"{good[0].text}\n\n*The judge step failed, so this is {good[0].seat}'s draft instead of a "
                    "merged answer.*"
                )

            details = build_details(search, file_warnings, drafts, critiques, rebuttals, notes, timings)
            output = f"{final_answer}{footer}\n\n{details}"
    except Exception as err:  # never leave the chat stuck on the "debating..." placeholder
        logger.exception("respond() crashed")
        output = f"Something went wrong inside the council: `{_short(err)}`. Details are in council.log."

    def append_reply(store):
        chat = store.get(cid)
        if chat is None:
            return None  # chat was deleted while we worked: don't bring it back
        chat["messages"].append({"role": "assistant", "content": output})
        chat["updated"] = _now_iso()
        return list(chat["messages"])

    saved_messages = update_chats(append_reply)
    if saved_messages is None:
        logger.warning("Chat %s was deleted during the run; reply not saved.", cid)
        yield gr.update(), gr.update(), format_quota_banner(), gr.update()
    else:
        yield _chat_view(cid, saved_messages), gr.update(), format_quota_banner(), gr.update()


# =====================================================================================
# CHAT-MANAGEMENT HANDLERS
# =====================================================================================
def _idle_delete_button():
    return gr.update(value=DELETE_LABEL, variant="secondary")


def init_ui_state():
    store = load_all_chats()
    choices = get_dropdown_choices(store)
    active_id = choices[0][1]
    VIEWING["id"] = active_id
    return gr.Dropdown(choices=choices, value=active_id), store[active_id]["messages"], format_quota_banner()


def create_new_chat():
    def fn(store):
        new_id = _new_chat_id(store)
        store[new_id] = _blank_chat()
        return new_id, get_dropdown_choices(store)

    new_id, choices = update_chats(fn)
    VIEWING["id"] = new_id
    return gr.Dropdown(choices=choices, value=new_id), [], _idle_delete_button(), False


def switch_chat(selected_id: str):
    # The dropdown also "changes" when the app itself updates it; ignore those (we're already showing it).
    if not selected_id or selected_id == VIEWING["id"]:
        return gr.update(), gr.update(), gr.update()
    store = load_all_chats()
    if selected_id in store:
        VIEWING["id"] = selected_id
        return store[selected_id]["messages"], _idle_delete_button(), False
    return gr.update(), gr.update(), gr.update()


def delete_current_chat(selected_id: str, armed: bool):
    if not selected_id:
        return gr.update(), gr.update(), gr.update(), False
    if not armed:  # first click only arms the button
        return gr.update(), gr.update(), gr.update(value=DELETE_CONFIRM_LABEL, variant="stop"), True

    def fn(store):
        store.pop(selected_id, None)
        if not store:
            store[_new_chat_id(store)] = _blank_chat()
        choices = get_dropdown_choices(store)
        next_id = choices[0][1]
        return choices, next_id, list(store[next_id]["messages"])

    choices, next_id, messages = update_chats(fn)
    VIEWING["id"] = next_id
    return gr.Dropdown(choices=choices, value=next_id), messages, _idle_delete_button(), False


def reset_delete_button():
    return _idle_delete_button(), False


def export_chat(selected_id: str):
    chat = load_all_chats().get(selected_id)
    if not chat:
        return gr.update(value=None, visible=False)
    EXPORT_DIR.mkdir(exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", chat.get("title", "chat"))[:40].strip("_") or "chat"
    path = EXPORT_DIR / f"{safe}-{selected_id}.md"
    lines = [f"# {chat.get('title', 'Chat')}", ""]
    for m in chat.get("messages", []):
        who = "You" if m.get("role") == "user" else "Council"
        lines += [f"## {who}", "", str(m.get("content", "")), ""]
    _atomic_write(path, "\n".join(lines))
    return gr.update(value=str(path), visible=True)


# =====================================================================================
# UI
# =====================================================================================
with gr.Blocks(title="3-AI Council (Multi-Chat)") as demo:
    gr.Markdown("# 3-AI Council (OpenRouter Primary + Seamless Groq 3-AI Failover)")
    quota_display = gr.Markdown(value=format_quota_banner)
    delete_armed = gr.State(False)

    with gr.Row():
        new_chat_btn = gr.Button("+ New Chat", variant="primary", scale=1)
        chat_selector = gr.Dropdown(
            label="Active Chat Thread (100% Isolated Memory)",
            choices=[],
            interactive=True,
            scale=3,
        )
        delete_chat_btn = gr.Button(DELETE_LABEL, variant="secondary", scale=1)
        export_btn = gr.Button("Export Chat (.md)", variant="secondary", scale=1)

    export_file = gr.File(label="Your exported chat", visible=False, interactive=False)

    with gr.Row():
        mode_radio = gr.Radio(
            choices=[MODE_FULL, MODE_DEEP, MODE_QUICK],
            value=MODE_FULL,
            label="Debate Mode",
        )
        web_checkbox = gr.Checkbox(
            value=True,
            label="Enable Live Web Search (Google -> DuckDuckGo Fallback)",
        )

    try:
        chatbot = gr.Chatbot(height=500, type="messages")  # Gradio 5 needs this
    except TypeError:
        chatbot = gr.Chatbot(height=500)  # Gradio 6+: messages format is the only one

    chat_input = gr.MultimodalTextbox(
        placeholder="Ask your 3-AI Council anything or attach files...",
        show_label=False,
    )

    chat_input.submit(
        fn=respond,
        inputs=[chat_input, chat_selector, mode_radio, web_checkbox],
        outputs=[chatbot, chat_selector, quota_display, chat_input],
    )
    chat_input.submit(fn=reset_delete_button, outputs=[delete_chat_btn, delete_armed])
    new_chat_btn.click(fn=create_new_chat, outputs=[chat_selector, chatbot, delete_chat_btn, delete_armed])
    chat_selector.change(fn=switch_chat, inputs=[chat_selector], outputs=[chatbot, delete_chat_btn, delete_armed])
    delete_chat_btn.click(
        fn=delete_current_chat,
        inputs=[chat_selector, delete_armed],
        outputs=[chat_selector, chatbot, delete_chat_btn, delete_armed],
    )
    export_btn.click(fn=export_chat, inputs=[chat_selector], outputs=[export_file])
    demo.load(fn=init_ui_state, outputs=[chat_selector, chatbot, quota_display])


def startup_checks() -> None:
    if not OPENROUTER_KEY:
        logger.warning("OPENROUTER_API_KEY is missing: every seat will use its Groq backup model.")
    if not GROQ_KEY:
        logger.warning("GROQ_API_KEY is missing: there is no backup team if OpenRouter fails.")
    if not SERPER_KEY:
        logger.info("SERPER_API_KEY is missing: web search will use DuckDuckGo only.")


if __name__ == "__main__":
    startup_checks()
    EXPORT_DIR.mkdir(exist_ok=True)
    demo.launch(allowed_paths=[str(EXPORT_DIR)])
