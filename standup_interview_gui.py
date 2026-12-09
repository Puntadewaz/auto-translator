#!/usr/bin/env python3
"""Interview prep page (phase 3). Local page on 127.0.0.1:7862.

Tabs:
  Inputs     upload a CV (PDF or text) and paste the job description, then generate the prep bank.
  Prep bank  read the stories and likely questions, and edit the JSON.
  Practice   pick a question, answer out loud (microphone), get feedback.

The page listens on 127.0.0.1 only.
"""

import atexit
import datetime as dt
import html
import json
import os
import time

# Gradio's analytics are off. The only outside calls are DeepSeek and Groq.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

import standup_interview as iv  # noqa: E402

HOST = "127.0.0.1"
PORT = 7862

_recorder = iv.Recorder()
atexit.register(_recorder.abort)


def _esc(text: str) -> str:
    return html.escape(text, quote=False)


def _question_choices(bank: dict | None) -> dict:
    if bank is None:
        return gr.update(choices=[], value=None)
    choices = [(f"{i}. {q['question']}", i - 1) for i, q in enumerate(bank["questions"], 1)]
    return gr.update(choices=choices, value=None)


def _bank_outputs(bank: dict | None) -> tuple:
    if bank is None:
        return (
            "No prep bank yet. Generate one on the Inputs tab.",
            "",
            _question_choices(None),
        )
    return (iv.render_bank_md(bank), json.dumps(bank, ensure_ascii=False, indent=2), _question_choices(bank))


def _build_and_save(cv: str, jd: str) -> tuple:
    started = time.monotonic()
    try:
        api_key, model = iv.get_deepseek()
        bank = iv.build_bank(api_key, model, cv, jd)
        iv.save_bank(bank)
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    except OSError as exc:
        raise gr.Error(f"Could not save to {iv.INTERVIEW_DIR}: {exc.strerror}.") from exc

    lines = [f"Prep bank saved to `{iv.BANK_JSON}` ({time.monotonic() - started:.0f}s)."]
    unverified = iv.ungrounded_numbers(bank, cv)
    if unverified:
        lines.append("⚠ Check these numbers against your CV. They do not appear in it: " + _esc(", ".join(unverified)))
    if bank["gaps"]:
        lines.append(f"{len(bank['gaps'])} gap(s) listed on the Prep bank tab.")
    return (*_bank_outputs(bank), "\n\n".join(lines))


def load_upload(path: str | None):
    if not path:
        return gr.update(), ""
    try:
        text = iv.read_document(path)
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    return text, "Text loaded. Check it and remove anything private before you generate."


def generate(cv_text: str, jd_text: str, redact_on: bool):
    try:
        cv, jd, notes = iv.prepare_inputs(cv_text or "", jd_text or "", redact_on=bool(redact_on))
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    except OSError as exc:
        raise gr.Error(f"Could not save the inputs: {exc.strerror}.") from exc
    bank_out = _build_and_save(cv, jd)
    return (*bank_out[:-1], "\n\n".join([*notes, bank_out[-1]]))


def regenerate():
    cv, jd = iv.load_saved_inputs()
    if not cv or not jd:
        raise gr.Error("No saved inputs yet. Generate from the Inputs tab first.")
    return _build_and_save(cv, jd)


def save_bank_edit(text: str):
    try:
        bank = iv.save_bank_json_text(text)
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    except OSError as exc:
        raise gr.Error(f"Could not save the prep bank: {exc.strerror}.") from exc
    return (*_bank_outputs(bank), "Edits saved.")


def load_page():
    cv, jd = iv.load_saved_inputs()
    try:
        bank = iv.load_bank()
        bank_out = _bank_outputs(bank)
        status = ""
    except iv.InterviewError as exc:
        bank_out = ("", "", _question_choices(None))
        status = f"⚠ {_esc(str(exc))}"
    return (cv, jd, *bank_out, status)


def start_recording():
    try:
        _recorder.start()
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    return f"● Recording. Speak your answer, then press **Stop**. Limit: {iv.MAX_RECORD_S // 60} minutes."


def stop_recording():
    try:
        pcm = _recorder.stop()
        text = iv.transcribe_answer(pcm)
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    return text, "Transcribed. Check the text, fix it if needed, then get feedback."


def get_feedback(question_idx, answer: str):
    try:
        bank = iv.load_bank()
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    if bank is None:
        raise gr.Error("No prep bank yet. Generate one on the Inputs tab first.")
    if question_idx is None:
        raise gr.Error("Pick a question first.")
    answer = (answer or "").strip()
    if not answer:
        raise gr.Error("Record or type an answer first.")

    entry = bank["questions"][int(question_idx)]
    story = next((s for s in bank["stories"] if s["id"] == entry["story_id"]), None)
    _, jd = iv.load_saved_inputs()
    try:
        api_key, model = iv.get_deepseek()
        fb = iv.request_feedback(api_key, model, entry["question"], story, answer, jd)
        when = dt.datetime.now()
        path = iv.save_practice(entry["question"], answer, fb, when)
    except iv.InterviewError as exc:
        raise gr.Error(str(exc)) from exc
    except OSError as exc:
        raise gr.Error(f"Could not save the session: {exc.strerror}.") from exc
    return iv.render_feedback_md(entry["question"], answer, fb, when), f"Saved to `{path}`."


with gr.Blocks(title="Interview prep") as demo:
    gr.Markdown(
        "# Interview prep\n"
        "Make a prep bank from your CV and a job description, then practise out loud. "
        "Only **DeepSeek** (text) and **Groq** (speech-to-text) are called."
    )

    with gr.Tabs():
        with gr.Tab("Inputs"):
            gr.Markdown(iv.PRIVACY_NOTE)
            upload = gr.File(
                label="CV (PDF, .txt or .md)",
                file_types=[".pdf", ".txt", ".md"],
                file_count="single",
                type="filepath",
            )
            cv_box = gr.Textbox(
                label="CV text (edit before you generate: remove address, phone, ID number)",
                lines=12,
                max_lines=30,
            )
            jd_box = gr.Textbox(label="Job description (paste the full text)", lines=8, max_lines=20)
            redact_box = gr.Checkbox(
                label="Auto-redact phone numbers, emails and 16-digit ID numbers before saving",
                value=True,
            )
            generate_btn = gr.Button("Generate prep bank", variant="primary")
            inputs_status = gr.Markdown()

        with gr.Tab("Prep bank"):
            bank_md = gr.Markdown()
            bank_json = gr.Textbox(
                label="Prep bank (JSON). Edit, then press Save edits. The structure is checked on save.",
                lines=24,
                max_lines=60,
            )
            with gr.Row():
                save_edit_btn = gr.Button("Save edits", variant="primary")
                regen_btn = gr.Button("Regenerate from saved inputs", variant="secondary")
            bank_status = gr.Markdown()

        with gr.Tab("Practice"):
            question_dd = gr.Dropdown(label="Question", choices=[], value=None, interactive=True)
            with gr.Row():
                rec_start_btn = gr.Button("Start recording", variant="primary")
                rec_stop_btn = gr.Button("Stop and transcribe", variant="stop")
            rec_status = gr.Markdown()
            answer_box = gr.Textbox(
                label="Your answer (from the microphone, or type it). Edit before you get feedback.",
                lines=5,
                max_lines=15,
            )
            feedback_btn = gr.Button("Get feedback", variant="primary")
            feedback_status = gr.Markdown()
            feedback_md = gr.Markdown()

    bank_outputs = [bank_md, bank_json, question_dd]

    demo.load(fn=load_page, inputs=None, outputs=[cv_box, jd_box, *bank_outputs, inputs_status])
    upload.change(fn=load_upload, inputs=[upload], outputs=[cv_box, inputs_status])
    generate_btn.click(
        fn=generate,
        inputs=[cv_box, jd_box, redact_box],
        outputs=[*bank_outputs, inputs_status],
        concurrency_limit=1,
    )
    save_edit_btn.click(fn=save_bank_edit, inputs=[bank_json], outputs=[*bank_outputs, bank_status], concurrency_limit=1)
    regen_btn.click(fn=regenerate, inputs=None, outputs=[*bank_outputs, bank_status], concurrency_limit=1)

    rec_start_btn.click(fn=start_recording, inputs=None, outputs=[rec_status], concurrency_limit=1)
    rec_stop_btn.click(fn=stop_recording, inputs=None, outputs=[answer_box, rec_status], concurrency_limit=1)
    feedback_btn.click(
        fn=get_feedback,
        inputs=[question_dd, answer_box],
        outputs=[feedback_md, feedback_status],
        concurrency_limit=1,
    )


if __name__ == "__main__":
    demo.launch(server_name=HOST, server_port=PORT, share=False)
