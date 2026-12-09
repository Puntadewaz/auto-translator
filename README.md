# Standup prep CLI (phase 1)

Type your daily update in Indonesian or rough English. Get 3 short, natural
English standup bullets, the Indonesian meaning of each one, and 1–2 useful
phrases. The result is printed and saved to `~/standup/YYYY-MM-DD.md`.

Works on Linux with Python 3. The only cloud service is the DeepSeek API.

> **Privacy:** whatever you type is sent to the DeepSeek API (servers in China).
> Don't paste confidential project details, customer data, or secrets. Check your
> company's policy on AI tools before using it for work content.

## 1. Setup

Requires Python 3.9+ (`python3 --version`).

```bash
cd "/path/to/auto-translator"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Get a DeepSeek API key

Create a key at the DeepSeek platform console (platform.deepseek.com → API keys).
Keep it secret. Don't put it in the repo or in shell history.

## 3. Set the API key (env var)

Set it for the current terminal session only:

```bash
export DEEPSEEK_API_KEY="sk-..."   # paste your key here
```

Optional: choose a different model. The default is `deepseek-flash`, which is
the model name in DeepSeek's current docs (checked 2026-11-25). Verify it
before relying on it:

```bash
export DEEPSEEK_MODEL="deepseek-flash"
```

To keep the key across sessions, add the `export` line to `~/.bashrc` or use a
secret manager. Do **not** commit it. The repo's `.gitignore` excludes `.env`
files, but the simplest safe option is to keep the key out of the project folder.

## 4. Run

With the venv active and `DEEPSEEK_API_KEY` set:

```bash
python standup_prep.py
```

Type your update, for example:

```
kemarin saya fix bug login, hari ini mau tulis test untuk payment,
blocker: belum dapat API key staging
```

Press **Ctrl-D** on a new line to send. Expect the result in a few seconds.
Output looks like:

```
## Standup prep: 2026-11-25 09:05

### Bullets
- **Yesterday:** I fixed the login bug.
  - _ID: Kemarin saya memperbaiki bug login._
- **Today:** I'll write tests for the payment flow.
  - _ID: Hari ini saya akan menulis tes untuk alur pembayaran._
- **Blockers:** I'm blocked on the staging API key.
  - _ID: Saya terhambat kunci API staging._

### Useful phrases
- "I'm blocked on..." - when something stops your work _(ID: saya terhambat oleh...)_
...
```

Saved notes go to `~/standup/`. Each day has one file, `YYYY-MM-DD.md`. If you
run the script again on the same day, the new result is appended below a `---` line.
The folder is created with owner-only permissions (`0700`), and files with `0600`.

## 5. Optional: browser GUI

A small page for the same tool: paste your update, click **Polish**, and read
the result underneath. It saves to the same `~/standup/YYYY-MM-DD.md` file as the CLI.

Install the GUI dependency (Gradio) in the same venv:

```bash
pip install -r requirements-gui.txt
```

Launch it, with `DEEPSEEK_API_KEY` set in the same terminal (step 3):

```bash
python standup_gui.py
```

Then open **http://127.0.0.1:7860** in your browser. The page listens on
`127.0.0.1` only, so other devices on your network cannot reach it, and no
public share link is created. Press **Ctrl-C** in the terminal to stop it.

The GUI does not send analytics. Gradio's telemetry is turned off inside
`standup_gui.py`. The only outside request is the DeepSeek API call.

## 6. Live translation during standups (phase 2)

Listens to the **other participants'** audio on this Linux machine, turns each
English sentence into text, and shows it with an Indonesian translation, a short
meaning, and answer keywords (newest on top). It does not use your microphone.

> **Privacy and screen-sharing:**
> - Audio is sent to **Groq** (speech-to-text). Text is sent to **DeepSeek** (translation).
>   Check your company's policy before using this in a work meeting.
> - Raw audio is never saved to disk. Transcripts are saved only if you tick the box.
> - If you upload a CV, its text is sent to DeepSeek with **every** sentence. It is held in
>   memory only, never saved, and dropped when the page process exits.
> - When you screen-share, share **one window or tab** with this page, **never the full screen**.

### Setup

Same venv as above. Nothing new to install: the Groq calls use the `openai` SDK.

1. **Install the PulseAudio tools** (`parec` and `pactl`). They are usually already present.
   - Fedora: `sudo dnf install pulseaudio-utils`
   - Debian / Ubuntu: `sudo apt install pulseaudio-utils`
   - Check: `command -v parec pactl` should print two paths.
2. **Get a Groq API key** at the Groq console (console.groq.com → API keys), then set it in the same terminal:
   ```bash
   export GROQ_API_KEY="gsk_..."   # paste your key here
   ```
3. **Set the DeepSeek key** exactly as in step 3 above (`DEEPSEEK_API_KEY`).
4. **Choose the audio source (optional).** By default the page listens to the
   monitor of your **default output device** (what your speakers or headphones play).
   If the wrong device is used, list the monitor sources:
   ```bash
   pactl list short sources
   ```
   Pick a name that ends in `.monitor` (the output device you use for the meeting), then:
   ```bash
   export STANDUP_MONITOR_SOURCE="alsa_output.usb-....analog-stereo.monitor"
   ```
   Names that do not end in `.monitor` (microphones) are refused on purpose.

### Run

```bash
python standup_live_gui.py
```

Open **http://127.0.0.1:7861**. Press **Start** when the meeting begins and
**Stop** when it ends. Nothing is recorded until you press Start. Tick the
checkbox if you want the transcript saved to `~/standup/YYYY-MM-DD-live.md`
(owner-only permissions).

Optional: upload your CV before pressing Start. It must be a plain-text `.txt` or
`.md` file of up to 20 KB. For a PDF, copy the text into a `.txt` file first. The
CV is used only to pick answer keywords that match your experience.

Test it first: play an English YouTube clip, press Start, and check that the
English and Indonesian lines appear a few seconds after each sentence ends.

### What you will see

- **EN:** the English sentence, as heard.
- **ID:** the Indonesian translation.
- **Meaning:** one plain-English line about what the speaker means.
- **Answer keywords:** only if the sentence is a question to you: 2–3 short keywords
  to help you form an answer. The page never shows full answer sentences.
- A status line shows the state. A ⚠ line shows recoverable problems, such as a Groq rate limit.

### Limits (phase 2)

- **Latency is not yet measured on your machine.** A sentence appears after the
  speaker pauses (about 0.7 s) and the chunk is transcribed and translated. A
  speaker who never pauses can delay it up to 15 s.
- Voice detection is a simple volume threshold. Tune it if speech is missed or
  noise is sent. The values are in `standup_live.py` (`MIN_RMS`, `NOISE_MULT`).
- A sentence is treated as complete at `.`, `!` or `?`. Otherwise it is sent after about 2 s of quiet.
- Groq's free tier has rate limits. Heavy use can give HTTP 429; the page shows it and skips that chunk.
- No after-call summary and no answer generation. The page never writes full answers. The optional CV only shapes the answer keywords.

## Troubleshooting

| Message | What to do |
|---|---|
| `DEEPSEEK_API_KEY is not set` | Repeat step 3 in this terminal. |
| `GROQ_API_KEY is not set` | Repeat step 2 of the live section in this terminal. |
| `parec not found` | Install `pulseaudio-utils` (see live setup, step 1). |
| `is not an output monitor` / `not found` | Use a name from `pactl list short sources` that ends in `.monitor`. |
| `Audio capture stopped unexpectedly` | Check `STANDUP_MONITOR_SOURCE`, then press Start again. |
| `Groq rejected GROQ_API_KEY` | Check the key. The live page must be started again. |
| `Groq rate limit (429)` | Wait a minute. One chunk was skipped; the page keeps working. |
| `DeepSeek rejected the API key` | Check the key, or create a new one. |
| `Could not reach api.deepseek.com` | Check your network connection. |
| `did not answer within 30s` | Try again. |
| `Could not use the response` | Try again. The model's output didn't match the expected format. |
| `the answer was cut off` | Try again. Or shorten the update. |
| `Input is N characters` | Limit is 4000 characters. Shorten the update. |

## Known limits (phase 1)

- Single request, no streaming. Speed depends on the DeepSeek API. Not yet
  measured on your machine.
- Output is printed as Markdown text. Not rendered.
- Live audio is covered in section 6 (phase 2). The overlay is still a later phase.

## Files

- `standup_prep.py` — the CLI, and the shared DeepSeek logic (`run_prep`) that the GUI also uses.
- `standup_gui.py` — the optional browser GUI (Gradio), bound to `127.0.0.1:7860`.
- `standup_live.py` — live pipeline (phase 2): monitor capture, VAD chunking, Groq Whisper, DeepSeek translation.
- `standup_live_gui.py` — the live browser page (Gradio), bound to `127.0.0.1:7861`.
- `test_standup_live.py` — offline unit tests (`python -m unittest test_standup_live`). No network needed.
- `requirements.txt` — `openai` SDK, used with DeepSeek's OpenAI-compatible endpoint (`https://api.deepseek.com`).
- `requirements-gui.txt` — adds Gradio for the GUI. Includes `requirements.txt`.
- `.gitignore` — excludes `.venv/`, `__pycache__/`, and `.env` files.
