#!/usr/bin/env python3
"""Standup prep GUI: a local browser page on top of standup_prep.

Paste or type your update, click "Polish", and get the same result the CLI
prints. The page listens on 127.0.0.1 only, so other machines on your network
cannot reach it. No public share link is created.
"""

import os

# Gradio's usage analytics are off by default here. The only outbound call
# this app should make is the DeepSeek API request.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from standup_prep import PrepError, get_config, run_prep, validate_update  # noqa: E402

HOST = "127.0.0.1"
PORT = 7860

PLACEHOLDER = (
    "kemarin saya fix bug login, hari ini mau tulis test untuk payment,\n"
    "blocker: belum dapat API key staging"
)


def polish(text: str) -> tuple[str, str]:
    try:
        update = validate_update(text or "")
        api_key, model = get_config()
        prep = run_prep(update, api_key, model)
    except PrepError as exc:
        raise gr.Error(str(exc)) from exc
    return prep.markdown, f"Saved to {prep.path} (DeepSeek call: {prep.seconds:.1f}s)"


with gr.Blocks(title="Standup prep") as demo:
    gr.Markdown("# Standup prep\nType your update in Indonesian or rough English, then click **Polish**.")
    update_box = gr.Textbox(
        label="Your update (yesterday / today / blockers)",
        placeholder=PLACEHOLDER,
        lines=8,
        max_lines=20,
    )
    polish_btn = gr.Button("Polish", variant="primary")
    result_md = gr.Markdown()
    status_md = gr.Markdown()

    polish_btn.click(
        fn=polish,
        inputs=[update_box],
        outputs=[result_md, status_md],
        concurrency_limit=1,
    )


if __name__ == "__main__":
    demo.launch(server_name=HOST, server_port=PORT, share=False)
