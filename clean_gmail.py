#!/usr/bin/env python3
"""
Gmail cleaner using Gmail API and Gemini (via OpenAI-compatible SDK).

Features:
- Reads messages across the account (supports in:anywhere) with pagination
- Username/email/domain whitelist to keep important senders
- Optional fast heuristics pre-filter (skip LLM for obvious promos)
- LLM classification with single-token '0' (keep) / '1' (delete)
- Dry-run by default; supports move to Trash or hard delete

Environment variables:
- OPENAI_API_KEY: API key (use your Gemini API key here)
- OPENAI_BASE_URL: Base URL for OpenAI-compatible Gemini endpoint
  Suggested: https://generativelanguage.googleapis.com/openai/

First run OAuth:
- Place OAuth client JSON as credentials.json in this directory
- The script will launch a browser to authorize and store token.json
"""

import argparse
import base64
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from email.utils import parseaddr
from typing import Dict, Generator, Iterable, List, Optional, Set, Tuple

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        return False

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable: Iterable, *args, **kwargs):  # type: ignore
        return iterable

try:
    from openai import OpenAI
except Exception as e:
    print("Missing dependency 'openai'. Install with: pip install -r requirements.txt", file=sys.stderr)
    raise


SCOPES = ["https://mail.google.com/"]


def setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG

    logger = logging.getLogger()
    logger.setLevel(level)

    # Remove existing handlers to avoid duplication if reconfigured
    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler only when verbosity >= 2 (i.e., -v used)
    if verbosity >= 2:
        fh = RotatingFileHandler(
            filename="log.log",
            maxBytes=25 * 1024 * 1024,  # 25 MB
            backupCount=3,
            encoding="utf-8",
        )
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)


def ensure_env_loaded() -> None:
    # Load .env if present
    load_dotenv()


def build_gmail_service(credentials_path: str = "credentials.json", token_path: str = "token.json"):
    creds: Optional[Credentials] = None
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)
    # Refresh token if needed
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as e:  # Refresh failed, re-login
            logging.warning("Token refresh failed, will re-authenticate: %s", e)
            creds = None

    if not creds or not creds.valid:
        if not os.path.exists(credentials_path):
            raise FileNotFoundError(
                f"Missing OAuth client file: {credentials_path}. See README for setup."
            )
        flow = InstalledAppFlow.from_client_secrets_file(credentials_path, SCOPES)
        creds = flow.run_local_server(port=0)
        with open(token_path, "w") as token_file:
            token_file.write(creds.to_json())

    service = build("gmail", "v1", credentials=creds)
    return service


def decode_body(data_b64: Optional[str]) -> str:
    if not data_b64:
        return ""
    try:
        # Gmail uses URL-safe base64
        missing_padding = 4 - (len(data_b64) % 4)
        if missing_padding and missing_padding != 4:
            data_b64 += "=" * missing_padding
        raw_bytes = base64.urlsafe_b64decode(data_b64)
        return raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        return ""


def strip_html(html: str) -> str:
    # Very light-weight HTML to text
    text = re.sub(r"<\s*style[\s\S]*?<\s*/\s*style\s*>", " ", html, flags=re.IGNORECASE)
    text = re.sub(r"<\s*script[\s\S]*?<\s*/\s*script\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_payload(payload: Dict) -> str:
    """Extract text content from Gmail message payload, preferring text/plain."""
    texts: List[str] = []

    def walk(part: Dict) -> None:
        mime = part.get("mimeType", "")
        body = part.get("body", {})
        data = body.get("data")
        parts = part.get("parts")

        if parts:
            for p in parts:
                walk(p)
            return

        if not data:
            return

        if mime.startswith("text/plain"):
            texts.append(decode_body(data))
        elif mime.startswith("text/html"):
            texts.append(strip_html(decode_body(data)))

    walk(payload)
    combined = "\n\n".join(t for t in texts if t)
    # Limit length to keep tokens low
    if len(combined) > 4000:
        combined = combined[:4000]
    return combined


def headers_to_dict(headers: List[Dict[str, str]]) -> Dict[str, str]:
    return {h.get("name", "").lower(): h.get("value", "") for h in headers or []}


@dataclass(frozen=True)
class Whitelist:
    usernames: Set[str]
    emails: Set[str]
    domains: Set[str]


def load_whitelist(file_path: Optional[str], inline_csv: Optional[str]) -> Whitelist:
    usernames: Set[str] = set()
    emails: Set[str] = set()
    domains: Set[str] = set()

    entries: List[str] = []
    if file_path and os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            entries += [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    if inline_csv:
        entries += [x.strip() for x in inline_csv.split(",") if x.strip()]

    for raw in entries:
        v = raw.lower()
        if v.startswith("@") and len(v) > 1:
            domains.add(v[1:])  # like @example.com
        elif "@" in v:
            emails.add(v)
        else:
            usernames.add(v)

    return Whitelist(usernames=usernames, emails=emails, domains=domains)


def is_whitelisted(sender_email: str, whitelist: Whitelist) -> bool:
    if not sender_email:
        return False
    sender_email = sender_email.lower()
    username = sender_email.split("@")[0]
    domain = sender_email.split("@")[-1]
    return (
        sender_email in whitelist.emails
        or username in whitelist.usernames
        or domain in whitelist.domains
    )


def obvious_marketing_heuristic(subject: str, body: str, headers: Dict[str, str]) -> bool:
    # Prefer to be conservative; this is optional and disabled by default
    if "list-unsubscribe" in headers:
        return True
    text = f"{subject}\n{body}".lower()
    patterns = [
        r"unsubscribe",
        r"view in browser",
        r"privacy policy",
        r"newsletter",
        r"sale",
        r"deal",
        r"promo",
        r"advert",
        r"marketing",
        r"% off",
        r"discount",
        r"coupon",
    ]
    return any(re.search(p, text) for p in patterns)


def build_openai_client() -> Tuple[OpenAI, str]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY (use your Gemini API key)")
    # Prefer Google's OpenAI-compatible v1beta endpoint
    base_url = os.getenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    if "openai/v1" in base_url and "generativelanguage.googleapis.com" in base_url:
        logging.warning(
            "Detected base URL '%s'. For Google OpenAI-compat use v1beta: https://generativelanguage.googleapis.com/v1beta/openai/",
            base_url,
        )
    model = os.getenv("MODEL", "gemini-2.5-flash")
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client, model


def classify_with_llm(client: OpenAI, model: str, *, sender: str, subject: str, body_excerpt: str) -> str:
    """
    Returns '0' (keep) or '1' (delete) as a text string.
    """
    # Keep the content short; body_excerpt should already be truncated
    instructions = (
        "You are a strict binary email filter. Output ONLY a single character: '0' or '1'.\n"
        "Classify as '1' (delete) if the email is spam, advertisement, social media notification, strava notification, other mindless notifications like discounts or promotions, or marketing/newsletter.\n"
        "Classify as '0' (keep) if the email is personal, transactional (receipts, 2FA), work-related, or important.\n"
        "Never include explanations."
    )
    user_content = (
        f"From: {sender}\n"
        f"Subject: {subject}\n"
        f"Body (truncated):\n{body_excerpt}\n\n"
        "Answer with 0 or 1 only."
    )
    def _call(c: OpenAI) -> str:
        resp = c.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": user_content},
            ],
            temperature=0,
            reasoning_effort="none",
            
        )
        text = (resp.choices[0].message.content or "").strip()
        return "1" if text.startswith("1") else "0"

    try:
        return _call(client)
    except Exception as e:
        msg = str(e)
        # Fallback once to v1beta endpoint if a 404 occurs on Google's compat API
        if "404" in msg and "generativelanguage.googleapis.com" in (os.getenv("OPENAI_BASE_URL", "")):
            try:
                fallback_client = OpenAI(
                    api_key=os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                )
                logging.info("Retrying LLM call against v1beta OpenAI-compat endpoint...")
                return _call(fallback_client)
            except Exception as e2:
                logging.warning("LLM fallback also failed, keeping (0): %s", e2)
                return "0"
        logging.warning("LLM classification failed, defaulting to keep (0): %s", e)
        return "0"


def fetch_message(service, user_id: str, msg_id: str) -> Dict:
    for attempt in range(5):
        try:
            return (
                service.users()
                .messages()
                .get(userId=user_id, id=msg_id, format="full")
                .execute()
            )
        except HttpError as e:
            if e.resp.status in {429, 500, 503}:
                backoff = 2 ** attempt
                logging.warning("Fetch retry in %ss due to %s", backoff, e.resp.status)
                time.sleep(backoff)
                continue
            raise
    raise RuntimeError("Failed to fetch message after retries")


def iter_message_ids(service, user_id: str, query: str, include_spam_trash: bool, page_size: int, max_total: Optional[int]) -> Generator[str, None, None]:
    total_seen = 0
    page_token: Optional[str] = None
    while True:
        for attempt in range(5):
            try:
                resp = (
                    service.users()
                    .messages()
                    .list(
                        userId=user_id,
                        q=query,
                        includeSpamTrash=include_spam_trash,
                        maxResults=page_size,
                        pageToken=page_token,
                    )
                    .execute()
                )
                break
            except HttpError as e:
                if e.resp.status in {429, 500, 503}:
                    backoff = 2 ** attempt
                    logging.warning("List retry in %ss due to %s", backoff, e.resp.status)
                    time.sleep(backoff)
                else:
                    raise

        ids = [m["id"] for m in resp.get("messages", [])]
        for msg_id in ids:
            yield msg_id
            total_seen += 1
            if max_total and total_seen >= max_total:
                return

        page_token = resp.get("nextPageToken")
        if not page_token:
            return


def main() -> None:
    ensure_env_loaded()

    parser = argparse.ArgumentParser(description="Clean Gmail using Gemini LLM")
    parser.add_argument("--user-id", default="me", help="Gmail user id (default: me)")
    parser.add_argument("--query", default="in:anywhere", help="Gmail search query (default: in:anywhere)")
    parser.add_argument("--include-spam-trash", action="store_true", default=True, help="Include spam/trash (default: True)")
    parser.add_argument("--no-include-spam-trash", dest="include_spam_trash", action="store_false")
    parser.add_argument("--page-size", type=int, default=500, help="List page size (<=500)")
    parser.add_argument("--max", dest="max_total", type=int, default=None, help="Max number of emails to process")
    parser.add_argument("--whitelist-file", default=None, help="Path to whitelist file (one entry per line)")
    parser.add_argument("--whitelist", default=None, help="Inline whitelist CSV (user, user@domain, @domain)")
    parser.add_argument("--prefilter", action="store_true", help="Enable heuristic prefiltering to skip LLM on obvious promos")
    parser.add_argument("--apply", action="store_true", help="Actually delete or trash (otherwise dry-run)")
    parser.add_argument("--hard-delete", action="store_true", help="Permanently delete instead of moving to Trash")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="Increase verbosity (-v, -vv)")

    args = parser.parse_args()
    setup_logging(args.verbose)

    logging.info("Building Gmail service...")
    service = build_gmail_service()

    whitelist = load_whitelist(args.whitelist_file, args.whitelist)
    logging.info(
        "Whitelist loaded: %d usernames, %d emails, %d domains",
        len(whitelist.usernames), len(whitelist.emails), len(whitelist.domains)
    )

    client, model = build_openai_client()
    logging.info("LLM client ready. Model=%s", model)

    user_id = args.user_id
    include_spam_trash = args.include_spam_trash
    page_size = max(1, min(500, args.page_size))

    kept = 0
    deleted = 0
    errors = 0

    logging.info("Processing messages...")
    msg_iter = iter_message_ids(service, user_id, args.query, include_spam_trash, page_size, args.max_total)
    for msg_id in tqdm(msg_iter, desc="Emails"):
        try:
            msg = fetch_message(service, user_id, msg_id)
            payload = msg.get("payload", {})
            headers = headers_to_dict(payload.get("headers", []))
            sender_name, sender_email = parseaddr(headers.get("from", ""))
            subject = headers.get("subject", "").strip()

            # Extract text content
            body_text = extract_text_from_payload(payload)
            excerpt = (body_text[:1500]).strip()

            # Whitelist short-circuit
            if is_whitelisted(sender_email, whitelist):
                kept += 1
                logging.debug("KEEP (whitelist) | from=%s | subject=%s", sender_email, subject)
                continue

            # Optional heuristic prefilter
            if args.prefilter and obvious_marketing_heuristic(subject, excerpt, headers):
                decision = "1"
            else:
                decision = classify_with_llm(client, model, sender=sender_email or sender_name, subject=subject, body_excerpt=excerpt)

            if decision == "1":
                if args.apply:
                    try:
                        if args.hard_delete:
                            service.users().messages().delete(userId=user_id, id=msg_id).execute()
                        else:
                            service.users().messages().trash(userId=user_id, id=msg_id).execute()
                        deleted += 1
                        logging.info("DELETE %s | from=%s | subject=%s", "HARD" if args.hard_delete else "TRASH", sender_email, subject)
                    except HttpError as e:
                        errors += 1
                        logging.error("Delete failed (%s): %s", e.resp.status if hasattr(e, "resp") else "?", e)
                else:
                    deleted += 1  # counted as would-delete
                    logging.info("DRY-RUN would delete | from=%s | subject=%s", sender_email, subject)
            else:
                kept += 1
                logging.debug("KEEP | from=%s | subject=%s", sender_email, subject)

        except Exception as e:  # Catch-all to continue processing
            errors += 1
            logging.exception("Error processing message %s: %s", msg_id, e)

    print()
    print("Summary:")
    print(f"  Kept:    {kept}")
    print(f"  Deleted: {deleted}{'' if args.apply else ' (dry-run)'}")
    print(f"  Errors:  {errors}")


if __name__ == "__main__":
    main()


