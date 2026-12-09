#!/usr/bin/env python3
"""Standup prep (phase 1).

Type your daily update in Indonesian or rough English (yesterday / today /
blockers). The script asks the DeepSeek API for:
  - 3 short, natural English bullets (one per section)
  - the Indonesian meaning of each bullet
  - 1-2 useful standup phrases

The result is printed and appended to ~/standup/YYYY-MM-DD.md.

Config (environment variables):
  DEEPSEEK_API_KEY  required. Never hard-code or commit this key.
  DEEPSEEK_MODEL    optional. Defaults to DEFAULT_MODEL below.
"""

import datetime as dt
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
)

BASE_URL = "https://api.deepseek.com"
# Per DeepSeek docs (api-docs.deepseek.com, checked 2026-11-25). Override with DEEPSEEK_MODEL.
DEFAULT_MODEL = "deepseek-flash"
REQUEST_TIMEOUT_S = 30.0
MAX_INPUT_CHARS = 4000
MAX_OUTPUT_TOKENS = 4000  # includes hidden reasoning tokens; see ask_deepseek
OUT_DIR = Path.home() / "standup"

SECTIONS = ("yesterday", "today", "blockers")
SECTION_LABEL = {"yesterday": "Yesterday", "today": "Today", "blockers": "Blockers"}

SYSTEM_PROMPT = """\
You help a non-native English speaker prepare for a daily standup.
The user writes their update in Indonesian or broken English, split into
yesterday / today / blockers. Reply with a single JSON object only, shaped like:
{
  "bullets": [
    {"section": "yesterday", "english": "...", "indonesian_meaning": "..."},
    {"section": "today", "english": "...", "indonesian_meaning": "..."},
    {"section": "blockers", "english": "...", "indonesian_meaning": "..."}
  ],
  "phrases": [
    {"phrase": "...", "use_when": "...", "indonesian_meaning": "..."}
  ]
}
Rules:
- Exactly 3 bullets, in the order yesterday, today, blockers.
- Each "english" is one short, natural spoken sentence (max 25 words) that a
  native speaker would say in a standup. Use plain words. Do not start it with
  the section name ("Yesterday", "Today"); the label is shown separately.
- If a section is empty or missing, write a short honest bullet such as
  "No blockers right now." Keep the user's facts exactly. Do not invent work,
  names, ticket numbers, numbers or accomplishments.
- "indonesian_meaning" is a faithful Indonesian translation of that bullet.
- "phrases": 1 or 2 reusable English standup phrases (for example
  "I'm blocked on ..." or "I'll sync with ... after this"), each with a short
  "use_when" in English and an Indonesian meaning.
"""


class PrepError(Exception):
    """A failure with a message that is safe to show to the user."""


def get_config() -> tuple[str, str]:
    """Return (api_key, model) from the environment, or raise PrepError."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise PrepError("DEEPSEEK_API_KEY is not set. See README.md, step 3.")
    model = os.environ.get("DEEPSEEK_MODEL", "").strip() or DEFAULT_MODEL
    return api_key, model


def validate_update(text: str) -> str:
    text = text.strip()
    if not text:
        raise PrepError("No input. Nothing was sent.")
    if len(text) > MAX_INPUT_CHARS:
        raise PrepError(
            f"Input is {len(text)} characters; the limit is {MAX_INPUT_CHARS}. "
            "Shorten it and try again."
        )
    return text


def read_update() -> str:
    if sys.stdin.isatty():
        print("Type your update (yesterday / today / blockers).")
        print("Finish with Ctrl-D on a new line.\n")
    try:
        return validate_update(sys.stdin.read())
    except PrepError as exc:
        sys.exit(str(exc))


def _is_filled(item: object, keys: tuple) -> bool:
    return isinstance(item, dict) and all(
        isinstance(item.get(k), str) and item[k].strip() for k in keys
    )


def parse_result(raw: str) -> dict:
    """Validate the model's JSON. Raise ValueError if the shape is wrong."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("the model did not return valid JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError("the model returned an unexpected JSON shape.")

    bullets = data.get("bullets")
    if not (isinstance(bullets, list) and len(bullets) == 3):
        raise ValueError("expected 3 bullets.")
    if not all(_is_filled(b, ("section", "english", "indonesian_meaning")) for b in bullets):
        raise ValueError("a bullet is missing text.")
    for b in bullets:
        b["section"] = b["section"].strip().lower()
    if [b["section"] for b in bullets] != list(SECTIONS):
        raise ValueError("bullets are not in yesterday / today / blockers order.")

    phrases = data.get("phrases")
    if not (isinstance(phrases, list) and phrases):
        raise ValueError("expected at least 1 phrase.")
    phrases = phrases[:2]
    if not all(_is_filled(p, ("phrase", "use_when", "indonesian_meaning")) for p in phrases):
        raise ValueError("a phrase is missing text.")

    return {"bullets": bullets, "phrases": phrases}


def ask_deepseek(client: OpenAI, model: str, update: str) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": update},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
        # The model's hidden reasoning counts against this limit too. 800 was
        # too tight: a long reasoning pass left no room for the answer.
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    if not response.choices:
        raise ValueError("DeepSeek returned no choices.")
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise ValueError("the answer was cut off before it finished.")
    if not choice.message.content:
        raise ValueError("DeepSeek returned an empty response.")
    return parse_result(choice.message.content)


def render(update: str, result: dict, when: dt.datetime) -> str:
    lines = [f"## Standup prep: {when:%Y-%m-%d %H:%M}", "", "### Bullets"]
    for b in result["bullets"]:
        lines.append(f"- **{SECTION_LABEL[b['section']]}:** {b['english']}")
        lines.append(f"  - _ID: {b['indonesian_meaning']}_")
    lines += ["", "### Useful phrases"]
    for p in result["phrases"]:
        lines.append(f'- "{p["phrase"]}" - {p["use_when"]} _(ID: {p["indonesian_meaning"]})_')
    lines += ["", "### Your input", ""]
    lines += [f"> {line}" for line in update.splitlines()]
    lines.append("")
    return "\n".join(lines)


def save(text: str, when: dt.datetime) -> Path:
    OUT_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = OUT_DIR / f"{when:%Y-%m-%d}.md"
    is_new = not path.exists()
    # Personal work notes: owner-only permissions.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        if not is_new:
            f.write("\n---\n\n")
        f.write(text)
    return path


@dataclass(frozen=True)
class Prep:
    markdown: str
    path: Path
    seconds: float


def run_prep(update: str, api_key: str, model: str) -> Prep:
    """Call DeepSeek, render the result, and save it. Shared by CLI and GUI.

    Raises PrepError with a user-safe message on any failure.
    """
    client = OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
        timeout=REQUEST_TIMEOUT_S,
        max_retries=2,
    )

    started = time.monotonic()
    try:
        result = ask_deepseek(client, model, update)
    except AuthenticationError as exc:
        raise PrepError("DeepSeek rejected the API key. Check DEEPSEEK_API_KEY.") from exc
    except APITimeoutError as exc:
        raise PrepError(f"DeepSeek did not answer within {REQUEST_TIMEOUT_S:.0f}s. Try again.") from exc
    except APIConnectionError as exc:
        raise PrepError("Could not reach api.deepseek.com. Check your network and try again.") from exc
    except APIStatusError as exc:
        raise PrepError(f"DeepSeek API error (HTTP {exc.status_code}). Try again later.") from exc
    except ValueError as exc:
        raise PrepError(f"Could not use the response: {exc} Try again.") from exc
    elapsed = time.monotonic() - started

    now = dt.datetime.now()
    text = render(update, result, now)
    try:
        path = save(text, now)
    except OSError as exc:
        raise PrepError(f"Could not save the note to {OUT_DIR}: {exc.strerror}.") from exc
    return Prep(markdown=text, path=path, seconds=elapsed)


def main() -> None:
    try:
        api_key, model = get_config()
    except PrepError as exc:
        sys.exit(str(exc))

    update = read_update()
    try:
        prep = run_prep(update, api_key, model)
    except PrepError as exc:
        sys.exit(str(exc))

    print(prep.markdown)
    print(f"Saved to {prep.path} (DeepSeek call: {prep.seconds:.1f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
