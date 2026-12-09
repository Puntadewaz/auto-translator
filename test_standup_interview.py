"""Offline tests for standup_interview. Run: python -m unittest test_standup_interview -v

No network calls: DeepSeek and Groq are replaced with stubs. Files are written to a temp folder.
"""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import standup_interview as iv


def sample_bank() -> dict:
    return {
        "stories": [
            {
                "id": "s1",
                "title": "Login latency fix",
                "situation": "The login page was slow.",
                "task": "Cut the latency.",
                "action": "I profiled the query and added an index.",
                "result": "Latency fell 40%.",
                "missing": [],
                "cue_keywords": ["login", "latency -40%", "index"],
            },
            {
                "id": "s2",
                "title": "Team lead on payments",
                "situation": "The payment team had no lead.",
                "task": "",
                "action": "I led 3 developers.",
                "result": "",
                "missing": ["T", "R"],
                "cue_keywords": ["payments", "led 3 devs", "mentoring"],
            },
        ],
        "questions": [
            {"question": "Tell me about a time you improved performance.", "story_id": "s1"},
            {"question": "How do you handle a team conflict?", "story_id": "s2"},
            {"question": "What is your view on microservices?", "story_id": None},
        ],
        "gaps": ["No Kubernetes experience in the CV."],
        "generated_at": "2026-12-09T10:00:00",
    }


class RedactTests(unittest.TestCase):
    def test_email_phone_and_id_are_removed(self):
        text = "Mail me at dewa@example.com or call +62 812-3456-7890. NIK 3201123456789012."
        out, counts = iv.redact(text)
        self.assertNotIn("dewa@example.com", out)
        self.assertNotIn("812-3456", out)
        self.assertNotIn("3201123456789012", out)
        self.assertEqual(counts, {"email": 1, "ID number": 1, "phone": 1})

    def test_year_ranges_and_short_numbers_are_kept(self):
        text = "Worked at Acme 2019-2021, led 3 devs, cut latency by 40%."
        out, counts = iv.redact(text)
        self.assertEqual(out, text)
        self.assertEqual(counts["phone"], 0)


class KeywordTests(unittest.TestCase):
    def test_sentences_and_duplicates_are_dropped(self):
        kws = iv.clean_keywords(["Project X", "I led the whole team.", "project x", "latency -40%", "", None])
        self.assertEqual(kws, ["Project X", "latency -40%"])

    def test_at_most_five_keywords(self):
        kws = iv.clean_keywords([f"kw{i}" for i in range(9)])
        self.assertEqual(len(kws), 5)


class BankValidationTests(unittest.TestCase):
    def test_valid_bank_round_trips(self):
        bank = iv.normalize_bank(sample_bank())
        self.assertEqual(len(bank["stories"]), 2)
        self.assertEqual(bank["stories"][1]["missing"], ["T", "R"])

    def test_empty_star_field_must_be_listed_as_missing(self):
        data = sample_bank()
        data["stories"][0]["result"] = ""
        with self.assertRaisesRegex(ValueError, "missing"):
            iv.normalize_bank(data)

    def test_story_needs_three_keywords(self):
        data = sample_bank()
        data["stories"][0]["cue_keywords"] = ["login", "index"]
        with self.assertRaisesRegex(ValueError, "3 to 5"):
            iv.normalize_bank(data)

    def test_question_must_point_to_existing_story(self):
        data = sample_bank()
        data["questions"][0]["story_id"] = "s9"
        with self.assertRaisesRegex(ValueError, "unknown story"):
            iv.normalize_bank(data)

    def test_duplicate_story_ids_are_rejected(self):
        data = sample_bank()
        data["stories"][1]["id"] = "s1"
        with self.assertRaisesRegex(ValueError, "repeated"):
            iv.normalize_bank(data)

    def test_too_many_stories_are_rejected(self):
        data = sample_bank()
        base = data["stories"][0]
        data["stories"] = [dict(base, id=f"s{i}") for i in range(1, 10)]
        with self.assertRaisesRegex(ValueError, "stories"):
            iv.normalize_bank(data)

    def test_missing_letter_must_be_star(self):
        data = sample_bank()
        data["stories"][1]["missing"] = ["X"]
        with self.assertRaisesRegex(ValueError, "S, T, A or R"):
            iv.normalize_bank(data)

    def test_render_marks_missing_parts(self):
        md = iv.render_bank_md(iv.normalize_bank(sample_bank()))
        self.assertIn("_missing from CV_", md)
        self.assertIn("`latency -40%`", md)
        self.assertIn("No Kubernetes experience", md)


class GroundingTests(unittest.TestCase):
    def test_numbers_not_in_cv_are_flagged(self):
        bank = iv.normalize_bank(sample_bank())
        cv = "Cut login latency by 40%. Led a team."  # "3" is not in this CV
        self.assertEqual(iv.ungrounded_numbers(bank, cv), ["3"])

    def test_thousand_separators_are_compared_by_digits(self):
        bank = iv.normalize_bank(sample_bank())
        bank["stories"][0]["result"] = "Saved 1200 hours."
        self.assertEqual(iv.ungrounded_numbers(bank, "Saved 1,200 hours. 40% faster. 3 devs."), [])


class FeedbackValidationTests(unittest.TestCase):
    def test_fix_that_does_not_quote_the_answer_is_dropped(self):
        answer = "I was work on the login bug."
        data = {
            "grammar_fixes": [
                {"original": "I was work", "fixed": "I worked", "why": "tense"},
                {"original": "invented phrase", "fixed": "something", "why": "x"},
            ],
            "natural_version": "I worked on the login bug.",
            "job_fit": "Good match for the backend role.",
            "missing_star": ["a", "T", "Z"],
            "next_step": "Say the result first.",
        }
        fb = iv.normalize_feedback(data, answer)
        self.assertEqual([f["original"] for f in fb["grammar_fixes"]], ["I was work"])
        self.assertEqual(fb["missing_star"], ["T", "A"])

    def test_empty_natural_version_is_rejected(self):
        with self.assertRaises(ValueError):
            iv.normalize_feedback({"natural_version": "", "job_fit": "x", "next_step": "y"}, "answer")


class StorageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name) / "interview"
        patches = mock.patch.multiple(
            iv,
            INTERVIEW_DIR=root,
            BANK_JSON=root / "bank.json",
            BANK_MD=root / "bank.md",
            CV_TXT=root / "cv.txt",
            JD_TXT=root / "jd.txt",
            PRACTICE_DIR=root / "practice",
        )
        patches.start()
        self.addCleanup(patches.stop)
        self.addCleanup(self._tmp.cleanup)
        self.root = root

    def test_files_are_owner_only(self):
        iv.save_bank(iv.normalize_bank(sample_bank()))
        for path in (iv.BANK_JSON, iv.BANK_MD):
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(self.root).st_mode), 0o700)

    def test_regenerate_keeps_a_backup_of_the_previous_bank(self):
        iv.save_bank(iv.normalize_bank(sample_bank()))
        edited = sample_bank()
        edited["gaps"] = ["Edited by hand."]
        iv.save_bank(iv.normalize_bank(edited))
        backups = list(self.root.glob("bank-*.json"))
        self.assertEqual(len(backups), 1)
        self.assertIn("No Kubernetes", backups[0].read_text(encoding="utf-8"))

    def test_invalid_json_edit_is_refused_and_not_saved(self):
        with self.assertRaisesRegex(iv.InterviewError, "not valid"):
            iv.save_bank_json_text("{not json")
        self.assertFalse(iv.BANK_JSON.exists())

    def test_saved_edit_is_validated(self):
        data = sample_bank()
        data["questions"][0]["story_id"] = "s9"
        with self.assertRaisesRegex(iv.InterviewError, "unknown story"):
            iv.save_bank_json_text(json.dumps(data))

    def test_load_bank_round_trip(self):
        iv.save_bank(iv.normalize_bank(sample_bank()))
        self.assertEqual(iv.load_bank()["stories"][0]["id"], "s1")

    def test_prepare_inputs_redacts_and_saves(self):
        cv, jd, notes = iv.prepare_inputs(
            "Reach me at dewa@example.com. Led the team 2019-2021.", "Backend role.", redact_on=True
        )
        self.assertNotIn("dewa@example.com", cv)
        self.assertIn("2019-2021", cv)
        self.assertEqual(iv.CV_TXT.read_text(encoding="utf-8"), cv)
        self.assertIn("email", notes[0])

    def test_prepare_inputs_refuses_empty_cv(self):
        with self.assertRaisesRegex(iv.InterviewError, "CV is empty"):
            iv.prepare_inputs("   ", "job", redact_on=True)

    def test_practice_session_is_saved_with_date_and_owner_only(self):
        fb = iv.normalize_feedback(
            {"natural_version": "I fixed it.", "job_fit": "Good.", "next_step": "Add the result.", "missing_star": ["R"]},
            "I fixed it.",
        )
        path = iv.save_practice("Tell me about a bug.", "I fixed it.", fb)
        self.assertRegex(path.name, r"^\d{4}-\d{2}-\d{2}-\d{6}\.md$")
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertIn("Missing STAR parts:** R", path.read_text(encoding="utf-8"))


class ReadDocumentTests(unittest.TestCase):
    def test_text_file_is_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "cv.txt")
            Path(p).write_text("Senior engineer.", encoding="utf-8")
            self.assertEqual(iv.read_document(p), "Senior engineer.")

    def test_binary_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "cv.txt")
            Path(p).write_bytes(b"\x00\x01binary")
            with self.assertRaises(iv.InterviewError):
                iv.read_document(p)

    def test_blank_pdf_has_no_text_and_says_so(self):
        from pypdf import PdfWriter

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "scan.pdf")
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)
            with open(p, "wb") as fh:
                writer.write(fh)
            with self.assertRaisesRegex(iv.InterviewError, "No text found"):
                iv.read_document(p)


class BuildBankTests(unittest.TestCase):
    def test_build_bank_uses_validated_output(self):
        with mock.patch.object(iv, "_deepseek_json", return_value=sample_bank()):
            bank = iv.build_bank("sk-test", "m", "cv text 40% 3", "jd text")
        self.assertEqual(len(bank["stories"]), 2)
        self.assertTrue(bank["generated_at"])

    def test_invalid_bank_output_becomes_a_user_message(self):
        with mock.patch.object(iv, "_deepseek_json", return_value={"stories": []}):
            with self.assertRaisesRegex(iv.InterviewError, "Could not use the prep bank"):
                iv.build_bank("sk-test", "m", "cv", "jd")


class RecorderTests(unittest.TestCase):
    def test_too_short_recording_is_refused(self):
        rec = iv.Recorder()
        fake_stream = mock.Mock()
        rec._stream = fake_stream
        rec._blocks = [b"\x00\x00" * 100]
        rec._size = 200
        with self.assertRaisesRegex(iv.InterviewError, "too short"):
            rec.stop()
        fake_stream.stop.assert_called_once()
        fake_stream.close.assert_called_once()

    def test_stop_without_start_is_refused(self):
        with self.assertRaisesRegex(iv.InterviewError, "Not recording"):
            iv.Recorder().stop()

    def test_empty_transcript_is_a_clear_message(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test"}), mock.patch.object(
            iv, "transcribe", return_value="   "
        ):
            with self.assertRaisesRegex(iv.InterviewError, "No speech"):
                iv.transcribe_answer(b"\x00\x00" * 16000)


if __name__ == "__main__":
    unittest.main()
