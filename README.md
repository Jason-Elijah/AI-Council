# AI Council

Ask one question, get an answer that three AIs have argued over first.

AI Council runs three different AI models as "seats" on a council. They each draft an answer, critique each other's work, and then a judge merges everything into one final answer. It runs locally in your browser (built with [Gradio](https://www.gradio.app/)) and is designed to work on **free tiers**: OpenRouter free models are the primary team, and Groq models automatically take over if one fails.

## How it works

```text
                 your question (+ optional web search and files)
                                   |
        +--------------------------+--------------------------+
        |                          |                          |
     Seat 1                     Seat 2                     Seat 3
 Practical Architect     Ruthless Skeptic & Coder    Holistic Synthesizer
        |                          |                          |
        +------------- Round 1: each seat writes a draft -----+
        +------------- Round 2: each seat critiques ----------+
        +------- (Deep mode) Round 3: seats rebut critiques --+
                                   |
                       Final round: the judge merges it all
                                   |
                  one answer + a collapsible "see the debate" section
```

The judge rotates between seats from message to message, so no single model always grades its own work. The judge also adds a short note on where the seats agreed and disagreed, which you'll find inside the collapsible debate section.

### Debate modes

| Mode | API calls per message | What happens |
|---|---|---|
| **Full 3-AI Council** | 7 | 3 drafts, 3 critiques, 1 judge |
| **Deep Debate** | 10 | Same, plus a rebuttal round before the judge |
| **Quick Mode** | 1 | The first available seat answers alone (saves quota) |

> **Tip to stretch free quotas:** Use **Quick Mode** for simple questions, and uncheck **Enable Live Web Search** when asking purely about an attached file so you don't spend Serper credits unnecessarily.

## Features

- **Automatic failover.** Every seat has a Groq backup model. If the OpenRouter model errors, times out, or returns an empty reply, its backup answers instead. The debate view shows which model really answered each seat.
- **Keeps going when a seat is down.** If one seat is unreachable the other two still debate. If only one is reachable you get its draft, and if none are, you get a readable error.
- **Circuit breaker.** A model that fails twice in a row is skipped for 5 minutes so you don't wait on timeouts.
- **Web search.** Google results via [Serper](https://serper.dev/) first, and DuckDuckGo when Serper has no key, no credits left, or fails. Results are cached for an hour and very short messages like "thanks" aren't searched.
- **Multiple chats.** Each chat has its own isolated memory. Create, switch, delete (click twice to confirm), and export any chat to Markdown.
- **File attachments.** Text and code files work out of the box. PDF and Word files work if you install the optional packages (`pypdf` and `python-docx`) listed in `requirements.txt`. Excerpts of recent files are remembered so follow-up questions still make sense.
- **Live quota tracker.** A banner shows roughly how many calls you have left today.
- **Progress updates** for each round while the council works.

## Setup

You need **Python 3.10 or newer**.

```bash
git clone https://github.com/Jason-Elijah/AI-Council.git
cd AI-Council

python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### API keys

Create a file called `.env` in the project folder:

```env
OPENROUTER_API_KEY=your-openrouter-key
GROQ_API_KEY=your-groq-key
SERPER_API_KEY=your-serper-key
```

| Key | Needed? | Get it at | If missing |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Recommended | [openrouter.ai](https://openrouter.ai/) | Every seat uses its Groq backup |
| `GROQ_API_KEY` | Recommended | [console.groq.com](https://console.groq.com/) | No backup team if OpenRouter fails |
| `SERPER_API_KEY` | Optional | [serper.dev](https://serper.dev/) | Web search uses DuckDuckGo only |

**Never commit your `.env` file or share your keys.** If a key was ever pushed to GitHub, revoke it and create a new one. Deleting the file does not remove it from git history.

### Run it

```bash
python app.py
```

Then open the address printed in the terminal (usually `http://127.0.0.1:7860`).

## Default models

| Seat | Role | Primary (OpenRouter, free) | Backup (Groq) |
|---|---|---|---|
| Seat 1 | Practical Architect | `nvidia/nemotron-3-ultra-550b-a55b:free` | `openai/gpt-oss-120b` |
| Seat 2 | Ruthless Skeptic & Coder | `particle-ai/particle-1:free` | `qwen/qwen3.8-27b` |
| Seat 3 | Holistic Synthesizer | `google/gemma-4-31b-it:free` | `openai/gpt-oss-20b` |

Free and preview models get renamed, limited, or retired fairly often. If one stops working, swap it in `.env` (see below) without touching the code.

## Configuration

Everything is optional. Add any of these to your `.env` to override the defaults.

| Setting | Default | Meaning |
|---|---|---|
| `SEAT1_MODEL`, `SEAT2_MODEL`, `SEAT3_MODEL` | see table above | OpenRouter model for each seat |
| `SEAT1_BACKUP`, `SEAT2_BACKUP`, `SEAT3_BACKUP` | see table above | Groq backup model for each seat |
| `OPENROUTER_DAILY_LIMIT` | `50` | Calls per day the tracker assumes for OpenRouter |
| `GROQ_DAILY_LIMIT` | `1000` | Calls per day the tracker assumes for Groq |
| `SERPER_LIFETIME_LIMIT` | `2500` | Total free Serper searches the tracker assumes |
| `OPENROUTER_TIMEOUT` | `60` | Seconds to wait for an OpenRouter reply |
| `GROQ_TIMEOUT` | `45` | Seconds to wait for a Groq reply |
| `MAX_FILE_CHARS` | `8000` | Max attachment text sent per message |
| `MAX_DRAFT_CHARS` | `6000` | Max length of a draft shown to critics and the judge |

The quota numbers are **local estimates**, not what your providers actually enforce. Check the OpenRouter, Groq, and Serper dashboards for the real limits. Daily counters reset at midnight UTC (8:00 AM in Singapore).

## Files the app creates

| File | What it is |
|---|---|
| `chats.json` | Your saved chats, as plain text on your computer |
| `usage.json` | The quota counters |
| `council.log` | A log of failures and fallbacks; check here first when something seems off |
| `exports/` | Chats you exported to Markdown |
| `chats.corrupt-*.json` | A backup, only created if `chats.json` ever became unreadable |

Add these to your `.gitignore` so your chat history, environment, and keys never end up in the repo:

```gitignore
.env
.venv/
__pycache__/
chats.json
usage.json
chat_history.json
council.log
exports/
chats.corrupt-*.json
*.tmp
```

## Troubleshooting

- **Every answer says "via Groq backup."** The OpenRouter calls are failing. Check `OPENROUTER_API_KEY` in your `.env`, then look at `council.log` for the exact error.
- **"No backup team" or both providers fail.** Check that `GROQ_API_KEY` is set and that your key is valid.
- **It's slow.** The big free models can take a while, especially in the critique and judge rounds. Deep Debate is slower than Full. Try Quick Mode for simple questions.
- **Search always says DuckDuckGo.** `SERPER_API_KEY` is missing or invalid, or your Serper credits are used up.
- **Chat window errors about message format.** Your Gradio version may be outdated. Run `pip install -U -r requirements.txt` and try again.
- **Something else.** Open `council.log`. Failures are written there with the model name and the error.

## Privacy

Your questions and attached files are sent to the AI providers you configured (OpenRouter, Groq, and the search services). Free model endpoints may log prompts or use them to improve their models, so avoid sending passwords, API keys, or other private data. Your chat history is stored locally in `chats.json` and is not encrypted.

## Limitations

- Image attachments aren't supported yet.
- Designed for one person on one computer, not as a shared multi-user server.
- Debates use several calls per message, so free-tier quotas go quickly.
- Free models can be rate-limited, renamed, or removed by their providers at any time.

## Tests

The tests use fake AI providers, so they use none of your API keys or quota.

```bash
python -m unittest -v test_council
```
