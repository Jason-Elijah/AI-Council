import os
import json
import uuid
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
import asyncio
import gradio as gr
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ddgs import DDGS

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")
USAGE_FILE = BASE_DIR / "usage.json"
CHATS_FILE = BASE_DIR / "chats.json"

openrouter_client = AsyncOpenAI(
    base_url="https://" + "openrouter.ai" + "/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY") or "missing",
    default_headers={
        "HTTP-Referer": "http://localhost:7860",
        "X-Title": "AI-Council",
    },
)

groq_client = AsyncOpenAI(
    base_url="https://" + "https://groq.com" + "/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY") or "missing",
)

# Team 1: Primary 3-AI Council (OpenRouter $0 Free Tier -> 50 calls/day = ~7 debates/day)
PRIMARY_SEAT_1 = "nvidia/nemotron-3-ultra-550b-a55b:free"
PRIMARY_SEAT_2 = "particle-ai/particle-1:free"
PRIMARY_SEAT_3 = "google/gemma-4-31b-it:free"

# Team 2: Automatic 3-AI Backup Council (Active Groq Models -> 1,000 calls/day)
BACKUP_MAP = {
    PRIMARY_SEAT_1: "openai/gpt-oss-120b",
    PRIMARY_SEAT_2: "qwen/qwen3.8-27b",
    PRIMARY_SEAT_3: "openai/gpt-oss-20b",
}


# --- Multi-Thread Persistent Storage (Zero Spillover Between Chats) ---
def load_all_chats() -> dict:
    """Load all saved chat threads from disk, migrating old chat_history.json if present."""
    if CHATS_FILE.exists():
        try:
            data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass

    # Migrate legacy single-chat file if it exists
    legacy_file = BASE_DIR / "chat_history.json"
    initial_messages = []
    initial_title = "New Chat"
    if legacy_file.exists():
        try:
            old_msgs = json.loads(legacy_file.read_text(encoding="utf-8"))
            if isinstance(old_msgs, list) and old_msgs:
                initial_messages = old_msgs
                first_user = next((m["content"] for m in old_msgs if m.get("role") == "user"), "Previous Chat")
                initial_title = first_user[:38] + ("..." if len(first_user) > 38 else "")
        except Exception:
            pass

    first_id = str(uuid.uuid4())[:8]
    store = {first_id: {"title": initial_title, "messages": initial_messages}}
    save_all_chats(store)
    return store


def save_all_chats(store: dict):
    try:
        CHATS_FILE.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def get_dropdown_choices(store: dict) -> list:
    """Return [(display_label, chat_id), ...] newest first."""
    return [(f"{info['title']} ({cid})", cid) for cid, info in reversed(list(store.items()))]


def init_ui_state():
    store = load_all_chats()
    choices = get_dropdown_choices(store)
    active_id = choices[0][1]
    messages = store[active_id]["messages"]
    return gr.Dropdown(choices=choices, value=active_id), messages, format_quota_banner()


def create_new_chat():
    store = load_all_chats()
    new_id = str(uuid.uuid4())[:8]
    store[new_id] = {"title": "New Chat", "messages": []}
    save_all_chats(store)
    choices = get_dropdown_choices(store)
    return gr.Dropdown(choices=choices, value=new_id), []


def switch_chat(selected_id: str):
    store = load_all_chats()
    if selected_id and selected_id in store:
        return store[selected_id]["messages"]
    return []


def delete_current_chat(selected_id: str):
    store = load_all_chats()
    if selected_id in store:
        del store[selected_id]
    if not store:
        new_id = str(uuid.uuid4())[:8]
        store[new_id] = {"title": "New Chat", "messages": []}
    save_all_chats(store)
    choices = get_dropdown_choices(store)
    next_id = choices[0][1]
    return gr.Dropdown(choices=choices, value=next_id), store[next_id]["messages"]


# --- Quota Tracking ---
def get_usage() -> dict:
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    default_data = {
        "date_utc": today_utc,
        "openrouter_calls": 0,
        "groq_calls": 0,
        "serper_used": 0,
    }
    if USAGE_FILE.exists():
        try:
            data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
            if data.get("date_utc") != today_utc:
                data["date_utc"] = today_utc
                data["openrouter_calls"] = 0
                data["groq_calls"] = 0
                USAGE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data
        except Exception:
            pass
    USAGE_FILE.write_text(json.dumps(default_data, indent=2), encoding="utf-8")
    return default_data


def record_usage(field: str, amount: int = 1):
    data = get_usage()
    data[field] = data.get(field, 0) + amount
    USAGE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def format_quota_banner() -> str:
    u = get_usage()
    or_used = u.get("openrouter_calls", 0)
    or_left = max(0, 50 - or_used)
    debates_left = or_left // 7

    groq_used = u.get("groq_calls", 0)
    groq_left = max(0, 1000 - groq_used)
    groq_debates_left = groq_left // 7

    serper_used = u.get("serper_used", 0)
    serper_left = max(0, 2500 - serper_used)

    has_groq = bool(os.environ.get("GROQ_API_KEY"))
    groq_status = f"**{groq_left:,} / 1,000** calls left (~{groq_debates_left} backup debates)" if has_groq else "Not configured (`GROQ_API_KEY` missing)"

    return (
        f"### Live Free Quota Tracker *(Resets daily at 8:00 AM SGT)*\n"
        f"- **Team 1 — OpenRouter (Primary):** **{or_left} / 50** calls left (**~{debates_left} full debates** remaining today)\n"
        f"- **Team 2 — Groq (Auto-Backup):** {groq_status}\n"
        f"- **Google Search (Serper):** **{serper_left:,} / 2,500** lifetime free searches remaining *(auto-switches to unlimited DuckDuckGo at 0)*"
    )


def search_web(query: str) -> str:
    api_key = os.environ.get("SERPER_API_KEY")
    serper_note = ""

    if api_key:
        try:
            serper_url = "https://" + "google.serper.dev" + "/search"
            req = urllib.request.Request(
                serper_url,
                data=json.dumps({"q": query, "num": 5}).encode("utf-8"),
                headers={
                    "X-API-KEY": api_key,
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                },
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            results = data.get("organic", [])
            if results:
                record_usage("serper_used", 1)
                formatted = "\n".join(
                    f"- {r.get('title', 'No Title')}: {r.get('snippet', '')} ({r.get('link', '')})"
                    for r in results
                )
                return f"[Source: Google Search via Serper]\n{formatted}"
            serper_note = "Google returned no results; switched to DuckDuckGo.\n"
        except Exception as e:
            serper_note = f"Google Search unavailable ({e}); switched to free DuckDuckGo fallback.\n"
    else:
        serper_note = "SERPER_API_KEY not found; using free DuckDuckGo.\n"

    try:
        ddg_results = DDGS().text(query, max_results=5)
        if not ddg_results:
            return f"{serper_note}No web results found."
        formatted_ddg = "\n".join(
            f"- {r.get('title', 'No Title')}: {r.get('body', '')} ({r.get('href', '')})"
            for r in ddg_results
        )
        return f"{serper_note}[Source: DuckDuckGo Fallback]\n{formatted_ddg}"
    except Exception as e:
        return f"{serper_note}DuckDuckGo fallback error: {e}"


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


async def call_seat(primary_model: str, system_prompt: str, user_prompt: str) -> str:
    try:
        response = await openrouter_client.chat.completions.create(
            model=primary_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            timeout=35.0,
        )
        record_usage("openrouter_calls", 1)
        return response.choices[0].message.content
    except Exception as openrouter_err:
        groq_model = BACKUP_MAP.get(primary_model, "openai/gpt-oss-120b")
        if os.environ.get("GROQ_API_KEY"):
            try:
                groq_resp = await groq_client.chat.completions.create(
                    model=groq_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    timeout=35.0,
                )
                record_usage("groq_calls", 1)
                return f"*(Groq Backup: `{groq_model}`)*\n\n{groq_resp.choices[0].message.content}"
            except Exception as groq_err:
                return f"[OpenRouter Error: {openrouter_err} | Groq Error: {groq_err}]"

        return f"[OpenRouter Timeout/Error: {openrouter_err}]"
async def respond(message: dict, active_chat_id: str, mode: str, use_web: bool):
    user_text = message.get("text", "").strip()
    files = message.get("files", [])

    store = load_all_chats()
    if not active_chat_id or active_chat_id not in store:
        active_chat_id = str(uuid.uuid4())[:8]
        store[active_chat_id] = {"title": "New Chat", "messages": []}

    history = store[active_chat_id]["messages"]

    if not user_text and not files:
        yield history, gr.update(), format_quota_banner(), gr.MultimodalTextbox(value=None)
        return

    display_user_msg = user_text if user_text else f"[Attached {len(files)} file(s)]"

    # Auto-name the chat thread from its first user message
    if not history:
        short_title = display_user_msg[:38] + ("..." if len(display_user_msg) > 38 else "")
        store[active_chat_id]["title"] = short_title

    history = history + [{"role": "user", "content": display_user_msg}]
    store[active_chat_id]["messages"] = history
    save_all_chats(store)

    choices = get_dropdown_choices(store)
    yield (
        history + [{"role": "assistant", "content": "*Council is researching and debating...*"}],
        gr.Dropdown(choices=choices, value=active_chat_id),
        format_quota_banner(),
        gr.MultimodalTextbox(value=None),
    )

    file_context = ""
    for f in files:
        try:
            content = Path(f).read_text(encoding="utf-8", errors="ignore")
            file_context += f"\n\n--- Attached File: {Path(f).name} ---\n{content[:15000]}"
        except Exception as e:
            file_context += f"\n\n[Could not read {Path(f).name}: {e}]"

    web_context = ""
    raw_web = "Live Web Search turned off."
    if use_web and user_text:
        raw_web = await asyncio.to_thread(search_web, user_text)
        web_context = f"\n\n--- Live Web Search Context ---\n{raw_web}"

    # Strictly uses ONLY history from active_chat_id
    memory_text = format_history(history[:-1])
    memory_block = f"--- Recent Conversation History ---\n{memory_text}\n\n" if memory_text else ""

    full_prompt = f"{memory_block}Current User Request:\n{user_text}{file_context}{web_context}"

    if mode.startswith("Quick"):
        reply = await call_seat(
            PRIMARY_SEAT_1,
            "You are a helpful, accurate AI assistant. Use any attached files, conversation history, or web context provided.",
            full_prompt,
        )
        history = history + [{"role": "assistant", "content": reply}]
        store[active_chat_id]["messages"] = history
        save_all_chats(store)
        yield history, gr.update(), format_quota_banner(), gr.MultimodalTextbox(value=None)
        return

    s1_draft, s2_draft, s3_draft = await asyncio.gather(
        call_seat(
            PRIMARY_SEAT_1,
            "You are Seat 1 (The Practical Architect). Deliver a clear, well-structured, actionable answer.",
            full_prompt,
        ),
        call_seat(
            PRIMARY_SEAT_2,
            "You are Seat 2 (The Ruthless Skeptic & Coder). Deliver a deeply analytical, step-by-step, fact-checked answer.",
            full_prompt,
        ),
        call_seat(
            PRIMARY_SEAT_3,
            "You are Seat 3 (The Holistic Synthesizer). Connect big-picture context, edge cases, and trade-offs.",
            full_prompt,
        ),
    )

    s1_critique, s2_critique, s3_critique = await asyncio.gather(
        call_seat(
            PRIMARY_SEAT_1,
            "Critique Seat 2's and Seat 3's drafts. Point out missing practical steps, blind spots, or unclear explanations.",
            f"User Request:\n{full_prompt}\n\nSeat 2 Draft:\n{s2_draft}\n\nSeat 3 Draft:\n{s3_draft}",
        ),
        call_seat(
            PRIMARY_SEAT_2,
            "Ruthlessly fact-check Seat 1's and Seat 3's drafts. Catch logical flaws, code bugs, or unsupported claims.",
            f"User Request:\n{full_prompt}\n\nSeat 1 Draft:\n{s1_draft}\n\nSeat 3 Draft:\n{s3_draft}",
        ),
        call_seat(
            PRIMARY_SEAT_3,
            "Critique Seat 1's and Seat 2's drafts for missed edge cases, broader context, or important caveats.",
            f"User Request:\n{full_prompt}\n\nSeat 1 Draft:\n{s1_draft}\n\nSeat 2 Draft:\n{s2_draft}",
        ),
    )

    synthesis_prompt = f"""User Request: {user_text}

--- Seat 1 Initial Answer ---
{s1_draft}

--- Seat 2 Initial Answer ---
{s2_draft}

--- Seat 3 Initial Answer ---
{s3_draft}

--- Seat 1 Critique ---
{s1_critique}

--- Seat 2 Critique ---
{s2_critique}

--- Seat 3 Critique ---
{s3_critique}

Merge all three drafts and critiques into one definitive, accurate, well-structured final response. Resolve all disagreements and incorporate the strongest corrections."""

    final_answer = await call_seat(
        PRIMARY_SEAT_1,
        "You are the Final Judge of a 3-AI Council. Deliver the single best, cleanest final answer without meta-commentary about the debate.",
        synthesis_prompt,
    )

    output = f"""{final_answer}

<details>
<summary><strong>View 3-AI Background Debate & Web Sources</strong></summary>

### Live Web Search Results Used
{raw_web}

---
### 1. Initial Drafts
**Seat 1 (Nemotron 3 Ultra 550B / Groq GPT-OSS-120B):**
{s1_draft}

---
**Seat 2 (Particle-1 DeepSeek V4.1 / Groq Qwen 3.8 27B):**
{s2_draft}

---
**Seat 3 (Google Gemma 4 31B / Groq OpenAI GPT-OSS-20B):**
{s3_draft}

---
### 2. Cross-Critiques
**Seat 1's Critique:**
{s1_critique}

---
**Seat 2's Critique:**
{s2_critique}

---
**Seat 3's Critique:**
{s3_critique}
</details>"""

    history = history + [{"role": "assistant", "content": output}]
    store[active_chat_id]["messages"] = history
    save_all_chats(store)
    yield history, gr.update(), format_quota_banner(), gr.MultimodalTextbox(value=None)


with gr.Blocks(title="3-AI Council (Multi-Chat)") as demo:
    gr.Markdown("# 3-AI Council (OpenRouter Primary + Seamless Groq 3-AI Failover)")
    quota_display = gr.Markdown(value=format_quota_banner)

    with gr.Row():
        new_chat_btn = gr.Button("+ New Chat", variant="primary", scale=1)
        chat_selector = gr.Dropdown(
            label="Active Chat Thread (100% Isolated Memory)",
            choices=[],
            interactive=True,
            scale=3,
        )
        delete_chat_btn = gr.Button("Delete Current Chat", variant="secondary", scale=1)

    with gr.Row():
        mode_radio = gr.Radio(
            choices=[
                "Full 3-AI Council (7 Calls/Msg)",
                "Quick Mode (1 Call/Msg - Saves Quota)",
            ],
            value="Full 3-AI Council (7 Calls/Msg)",
            label="Debate Mode",
        )
        web_checkbox = gr.Checkbox(
            value=True,
            label="Enable Live Web Search (Google -> DuckDuckGo Fallback)",
        )

    chatbot = gr.Chatbot(height=500)
    chat_input = gr.MultimodalTextbox(
        placeholder="Ask your 3-AI Council anything or attach files...",
        show_label=False,
    )

    chat_input.submit(
        fn=respond,
        inputs=[chat_input, chat_selector, mode_radio, web_checkbox],
        outputs=[chatbot, chat_selector, quota_display, chat_input],
    )
    new_chat_btn.click(fn=create_new_chat, outputs=[chat_selector, chatbot])
    chat_selector.change(fn=switch_chat, inputs=[chat_selector], outputs=[chatbot])
    delete_chat_btn.click(fn=delete_current_chat, inputs=[chat_selector], outputs=[chat_selector, chatbot])
    demo.load(fn=init_ui_state, outputs=[chat_selector, chatbot, quota_display])

if __name__ == "__main__":
    demo.launch()
