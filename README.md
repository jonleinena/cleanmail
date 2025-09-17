# Clean your Gmail inbox with AI

Pet project to clean gmail inbox with AI to filter whether an email should be deleted or not past the basic waitlist & promo keywords using plain python. Tested and working!

## Description

This script reads your Gmail and deletes uninteresting emails (spam/ads/marketing newsletters) using an LLM. A whitelist protects important senders. The LLM is Gemini, accessed through the OpenAI-compatible Python SDK by pointing it at Google's compatibility endpoint.

### What it does
- Iterates through messages (default: `in:anywhere`, can be changed)
- Skips emails from whitelisted usernames/emails/domains
- Classifies each remaining email via the LLM to either keep (`0`) or delete (`1`)
- Dry-run by default. You must pass `--apply` to actually delete (move to Trash or hard delete)

### Requirements
- Python 3.9+
- A Google Cloud project with Gmail API enabled
- OAuth 2.0 Client ID (Desktop) JSON saved as `credentials.json`
- A Gemini API key (Google AI Studio or Vertex AI, see below)

### Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure Gmail API credentials
1. Create a Google Cloud project: `https://console.cloud.google.com/`
2. Enable the Gmail API: APIs & Services → Library → search "Gmail API" → Enable.
3. Configure OAuth consent screen: set to External (for personal use), fill basics. You can keep it in testing mode.
4. Create OAuth 2.0 Client ID: APIs & Services → Credentials → Create Credentials → OAuth client ID → Application type: Desktop app.
5. Download the JSON and save it next to this script as `credentials.json`.

First run will prompt you to log in via a browser and will create `token.json`.

### Configure Gemini through OpenAI SDK
This project uses the official `openai` Python library, pointed at Google's OpenAI-compatible endpoint.

Set these environment variables:
```bash
export OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
# Use your Gemini API key here (from Google AI Studio or Vertex AI)
export OPENAI_API_KEY=YOUR_GEMINI_API_KEY
```

- Get a Gemini API key from Google AI Studio: `https://aistudio.google.com/app/apikey`
- Or use Vertex AI with the OpenAI compatibility endpoint (ensure the feature is enabled in your project/region).

Default model is `gemini-2.5-flash`. You can override with:
```bash
export MODEL=gemini-2.5-flash
```

### Whitelist format
You can pass a file via `--whitelist-file` or an inline CSV via `--whitelist`. Each entry is one of:
- `user` → matches `user@anything`
- `user@example.com` → exact email address
- `@example.com` → any sender at that domain

Example file (`whitelist.txt`):
```
# friends and important services
alice
bob@example.com
@company.com
```

### Run (dry-run first)
```bash
python clean_gmail.py \
  --query "in:anywhere" \
  --whitelist-file whitelist.txt \
  --max 100 \
  --prefilter  # optional; skips LLM for obvious newsletters
```

Nothing is deleted until you add `--apply`:
```bash
python clean_gmail.py --apply --prefilter --max 100
```

By default, deletions move messages to Trash. Use `--hard-delete` to permanently delete:
```bash
python clean_gmail.py --apply --hard-delete --max 50
```

### Logging
- Console logging level is controlled by `-v` flags: none → warnings only, `-v` → info, `-vv` → debug.
- When run with `-vv` (or higher), logs are also written to `log.log` with rotation up to 25MB (3 backups).

### How classification works
- The prompt forces the model to output a single character: `'0'` (keep) or `'1'` (delete)
- We pass only the sender, subject, and a truncated body excerpt to minimize tokens
- Optional heuristic prefilter detects clear marketing/newsletters to save LLM calls

### Safety notes
- Start with `--max 50` and `--apply` omitted (dry-run) to inspect results
- Keep `token.json` and `credentials.json` private
- You can adjust the Gmail search query with `--query` (e.g., `in:inbox newer_than:2y`)

### Troubleshooting
- `Missing OAuth client file: credentials.json`: Follow the Gmail setup steps above.
- `Missing OPENAI_API_KEY`: Set your Gemini API key in `OPENAI_API_KEY` and the base URL.
- Rate limits: The script retries on 429/500/503 with exponential backoff.


