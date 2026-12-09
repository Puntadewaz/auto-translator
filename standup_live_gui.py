#!/usr/bin/env python3
"""Live standup translation page (phase 2). Local page on 127.0.0.1:7861.

Press Start and the page listens to the other participants' audio (system
output, not your mic). Each finished English sentence appears with its
Indonesian translation, a short meaning, and answer keywords, newest on top.

Share ONE window or tab when screen-sharing, never the full screen.
"""

import atexit
import html
import os
import threading

# Gradio's analytics are off. The only outside calls are Groq and DeepSeek.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from standup_live import (  # noqa: E402
    LiveError,
    LiveSession,
    Snapshot,
    Utterance,
    get_live_config,
    read_cv,
)

HOST = "127.0.0.1"
PORT = 7861
SHOW_LAST = 50

_lock = threading.Lock()
_session: LiveSession | None = None


def _esc(text: str) -> str:
    return html.escape(text, quote=False)


def start(save: bool, cv_path: str | None) -> None:
    global _session
    with _lock:
        if _session is not None and _session.running:
            return
        try:
            groq_key, deepseek_key, model, source = get_live_config()
            cv_text = read_cv(cv_path) if cv_path else ""
            session = LiveSession(
                source=source,
                groq_key=groq_key,
                deepseek_key=deepseek_key,
                deepseek_model=model,
                save=bool(save),
                cv_text=cv_text,
            )
            session.start()
        except LiveError as exc:
            raise gr.Error(str(exc)) from exc
        _session = session


def stop() -> None:
    with _lock:
        session = _session
    if session is not None:
        session.stop()


def _render_status(snap: Snapshot | None) -> str:
    if snap is None or snap.state == "idle":
        return "Idle. Press **Start** to listen to the meeting audio."
    count = len(snap.utterances)
    if snap.state == "listening":
        line = f"● **Listening** · {count} sentence(s)"
    elif snap.state == "stopping":
        line = "Stopping… finishing the last audio."
    elif snap.state == "stopped":
        line = f"Stopped · {count} sentence(s)"
    else:
        line = f"**Error:** {_esc(snap.message or 'unknown error')}"
    if snap.warning:
        line += f"\n\n⚠ {_esc(snap.warning)}"
    return line


def _render_card(utt: Utterance) -> str:
    lines = [f"### {utt.at:%H:%M:%S}", "", f"**EN:** {_esc(utt.english)}"]
    if utt.translation is not None:
        t = utt.translation
        lines.append(f"**ID:** {_esc(t.id_translation)}")
        if t.meaning:
            lines.append(f"*Meaning:* {_esc(t.meaning)}")
        if t.cue_keywords:
            keywords = " · ".join(f"`{_esc(k)}`" for k in t.cue_keywords)
            lines.append(f"**Answer keywords:** {keywords}")
    if utt.error:
        lines.append(f"⚠ Translation unavailable: {_esc(utt.error)}")
    return "\n".join(lines)


def _render_results(snap: Snapshot | None) -> str:
    if snap is None or not snap.utterances:
        return ""
    cards = [_render_card(u) for u in snap.utterances[:SHOW_LAST]]
    return "\n\n---\n\n".join(cards)


def refresh():
    with _lock:
        session = _session
    snap = session.snapshot() if session is not None else None
    running = snap is not None and snap.state in ("listening", "stopping")
    return (
        _render_status(snap),
        _render_results(snap),
        gr.update(interactive=not running),
        gr.update(interactive=snap is not None and snap.state == "listening"),
        gr.update(interactive=not running),
    )


def _shutdown() -> None:
    stop()


with gr.Blocks(title="Standup live") as demo:
    gr.Markdown(
        "# Standup live\n"
        "Listens to the other participants (system audio). Sentences are sent to "
        "**Groq** (speech-to-text) and **DeepSeek** (translation). Share **one "
        "window or tab** when screen-sharing, never the full screen."
    )
    with gr.Row():
        start_btn = gr.Button("Start", variant="primary")
        stop_btn = gr.Button("Stop", variant="stop", interactive=False)
    save_box = gr.Checkbox(
        label="Save transcript + translations to ~/standup/YYYY-MM-DD-live.md",
        value=False,
    )
    cv_file = gr.File(
        label="Optional CV (.txt or .md, up to 20 KB). Its text is sent to DeepSeek with each sentence.",
        file_types=[".txt", ".md"],
        file_count="single",
        type="filepath",
    )
    status_md = gr.Markdown()
    results_md = gr.Markdown()
    timer = gr.Timer(1.0)

    start_btn.click(fn=start, inputs=[save_box, cv_file], outputs=None, concurrency_limit=1)
    stop_btn.click(fn=stop, inputs=None, outputs=None, concurrency_limit=1)
    timer.tick(
        fn=refresh,
        inputs=None,
        outputs=[status_md, results_md, start_btn, stop_btn, cv_file],
        show_progress="hidden",
    )


if __name__ == "__main__":
    atexit.register(_shutdown)
    demo.launch(server_name=HOST, server_port=PORT, share=False)
