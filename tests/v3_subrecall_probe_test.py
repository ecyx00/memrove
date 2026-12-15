#!/usr/bin/env python3
"""Subagent recall never serves the owner's harness probes ("Run exactly this Bash command once ...") as task memory: one rule, embed.owner_text, applies in the
dense lane, the idea-card hits and the bm25 fallback; real owner messages (Turkish chat, English prompts that are tasks) still pass. Wordings are neutral copies of the real shapes."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "template/.claude/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True
import memrove_v3_chatlog as CL  # noqa: E402
import memrove_v3_chatsearch as cs  # noqa: E402
import memrove_v3_embed as emb  # noqa: E402
import memrove_v3_subrecall as SR  # noqa: E402

PROBES = [
    "Run exactly this Bash command once and then report its full output verbatim: echo hi",
    "Without any tool: does your context contain the text 'zzz'? Answer YES or NO.",
    "Memory: you may run only `memrove search` and `memrove show`. Never run any other memrove command.\n\nRun the shell command: memrove search \"x\" | head -5\nReply with line 1 \"ok\".",
    "Run in the foreground: grep -r zzqq /tmp/none || true. Reply with one word: done.",
    "Load the Monitor tool with ToolSearch (query select:Monitor). Then call Monitor once with command 'echo hi'.",
    "NONCE-w1b. Minimal prose. Call Agent subagent_type \"wm\" with prompt: \"Where is X?\" Report its answer in 3 lines.",
    "Report in one line each whether these succeeded or were denied: 1) Bash `ls` 2) Read ~/x",
    "Reply with the single word ok.",
    "Read /tmp/a/notes.md and print its content. If permission is denied say DENIED.",
    "Sadece analiz. Run exactly this bash command once: echo hi then reply one line.",
]
REAL = [
    "readmeyi neden güncellemedim? güncel haritalar, ssler açıklamalar vs",
    "run B de hangi sahneler başarılı olup hangileri başarısız olmuştu? patchde neler bozulmuştu?",
    "RUN python -m pip install --upgrade pip bu komutu silsem ne olur çalışır mı yoksa",
    "Implement the plan as specified, it is attached for your reference. Do NOT edit the plan file itself.",
    "Based on everything you know about me, roast me and don't hold back. Say it in Turkish slang",
    "memrove search de gelişmeli. ayrıca şu Hub & spoke araştırıldı mı? bash çıktıları için kendimiz bir şeyler yapabilir miyiz?",
    "We decided the exporter keeps the original timestamps; do not reorder the rows.",
    "Run the tests and print one line per failure",
    "Run the migration and report any error; use the staging db",
    "Testleri çalıştır ve her hata için bir satır yazdır",
    "Migration'ı çalıştır, hata varsa raporla; staging db kullan",
]
AGENT_ORDERS = [
    "Director: the owner wants the exporter fixed first. Finish the queue, then stop.",
    "Goal: fix the hook. Done: tests pass.",
]


# Multi-line owner messages (paragraphs, numbered answers, a fenced snippet with a question) stay; pasted prompts, notes, orders and shell output go.
OWNER_LONG = [
    "compaction yapılıyor ama kaliteyi arttırmıyor muyuz biz?\n\nbu çıktılar için hangi çalışmalar var? işe yaramıyor mu?\n\nbaşka varsa onları da araştır.\n\nkurallar güncellenmemiş sanırım baya geliştirme yapmıştık.\n\nbaşka projenin kuralları değil orada yapılanlar işimize yarar",
    "1. günde 50 değerlendirme diye bir sınır koymak mantıksız.\n2. tamamını okumayı beklemek saçma, çer çöp dolu olacak.\n3. bunları ayırt etmenin yollarını ara.",
    "```\nA\n├── B\n└── C\n```\nsadece bunlar mı vardı emin misin?",
    "nerede çalıştığını bilmiyorum backendin user@host app % cd backend\nsource .venv/bin/activate\nuvicorn app:main",
    "[Image #3] linke tıkladığımda açılmıyor.\n[Image #4] font çok büyük.\n[Image #5] bir de renkler",
]
NOT_OWNER = [
    "Here is a note offered by a side agent:\n> Heads up · bir not\n>\n> **Ne oldu** bir şey",
    "Director: owner change, the Kurtuluş film is now in ENGLISH. Read the last section of notes/task.md and follow it.",
    "Director: continue the queue without waiting.\n(1) Read QUEUE.md.\n(2) Stop when the disk is full.",
    "<bash-input> cd /tmp && ls</bash-input>",
    "<!-- FindingID: x.01 Source: a.py -->\nLokasyon: a.py:10\nSorun: bir şey",
    "user@host ~ % curl -I http://localhost:5173/\nHTTP/1.1 200 OK\nServer: x\nDate: y",
    "(base) user@host ~ % cd Desktop\ncd: no such file or directory: Desktop\n",
    "Goal: fix the harness so the next attempt runs.\nScope: edit run.py only.\nDone: python3 check.py prints ok.",
    "- item one\n- item two\n- item three\n- item four",
    "```\nTraceback (most recent call last):\n  File x\n```",
    "Görev 2: Kota zamanlamasını düzelt\nNeden? Kota erken düşülüyor.\nAdımlar: bir, iki, üç",
]


class OwnerTextTest(unittest.TestCase):
    def test_multi_line_owner_messages_stay(self):
        for t in OWNER_LONG:
            self.assertTrue(emb.owner_text(t), t)

    def test_imported_chats_keep_the_strict_shape(self):
        for t in ("1. bir şey\n2. başka şey\n3. üçüncü", "```\n{}\n```", "a\nb\nc\nd\ne\nf\ng\nh\ni"):
            self.assertFalse(emb.owner_text(t, imported=True), t)
        self.assertTrue(emb.owner_text(OWNER_LONG[0].replace("\n\n", "\n"), imported=True))

    def test_pasted_material_goes(self):
        for t in NOT_OWNER:
            self.assertFalse(emb.owner_text(t), t)

    def test_probes_are_not_owner_text(self):
        for t in PROBES:
            self.assertFalse(emb.owner_text(t), t)

    def test_real_messages_stay(self):
        for t in REAL:
            self.assertFalse(emb.is_probe(t), t)
            if not t.startswith("Run the"):   # owner_text drops a "run the " opener as a pasted order; that is not the probe rule
                self.assertTrue(emb.owner_text(t), t)

    def test_agent_orders(self):
        for t in AGENT_ORDERS:
            self.assertTrue(emb.agent_order(t), t)
        self.assertTrue(emb.agent_order("Here is a note offered by a side agent:\n\n> Heads up · bir not\n> - madde"))
        self.assertFalse(emb.agent_order("Here is a note offered by a side agent:\n\n> Heads up · bir not\n\ndüğmeler hep görünmeli."))   # the owner's reply under the note stays recallable
        for t in REAL + OWNER_LONG:
            self.assertFalse(emb.agent_order(t), t)


class LanesTest(unittest.TestCase):
    BRIEF = "zorblax exporter timestamps ordering"
    PROBE = "Run exactly this Bash command once and report its full output verbatim: zorblax exporter timestamps ordering"
    REAL = "we decided the zorblax exporter must keep the original timestamps and ordering"

    def test_dense_and_card_hits_drop_the_probe(self):
        rows = [(-0.9, (1, "2026-10-13", "user", self.PROBE)), (-0.8, (2, "2026-11-01", "user", self.REAL))]
        with mock.patch.object(SR, "_dense", return_value=rows), mock.patch.object(SR, "_meta", return_value={}):
            self.assertEqual([c["id"] for c in SR.candidates("/nonexistent", self.BRIEF)], ["msg:2"])

    def test_agent_orders_reach_no_lane(self):
        order = "Director: the owner wants the zorblax exporter to keep the original timestamps and ordering. Do it."
        rows = [(-0.9, (1, "2026-10-13", "user", order)), (-0.8, (2, "2026-11-01", "user", self.REAL))]
        with mock.patch.object(SR, "_dense", return_value=rows), mock.patch.object(SR, "_meta", return_value={}):
            self.assertEqual([c["id"] for c in SR.candidates("/nonexistent", self.BRIEF)], ["msg:2"])
        st = Path(tempfile.mkdtemp(prefix="subrecall-order-"))
        CL.append(st, [{"kind": "user", "text": t, "date": "2026-11-01", "src": "claude"} for t in (order, self.REAL)])
        cs.sync(st)
        with mock.patch.object(SR, "_dense", side_effect=OSError("daemon down")), mock.patch.object(cs, "records", return_value=[]), mock.patch.object(SR, "_meta", return_value={}):
            self.assertEqual([c["text"] for c in SR.candidates(st, self.BRIEF)], [self.REAL])

    def test_bm25_fallback_drops_the_probe(self):
        st = Path(tempfile.mkdtemp(prefix="subrecall-probe-"))
        CL.append(st, [{"kind": "user", "text": t, "date": "2026-11-01", "src": "claude"} for t in (self.PROBE, self.REAL)])
        cs.sync(st)
        with mock.patch.object(SR, "_dense", side_effect=OSError("daemon down")), mock.patch.object(cs, "records", return_value=[]), mock.patch.object(SR, "_meta", return_value={}):
            texts = [c["text"] for c in SR.candidates(st, self.BRIEF)]
        self.assertEqual(texts, [self.REAL])


class DirectorWordTest(unittest.TestCase):
    def test_owner_chat_about_the_director_is_kept(self):   # only the "Director:" order opener is an agent's
        import memrove_v3_embed as e
        t = "Director agent neden durdu, kuyruk bitmedi mi?"
        self.assertEqual((e.owner_text(t), e.agent_order(t)), (True, False))
        self.assertTrue(e.agent_order("Director: the owner has paused this film."))


if __name__ == "__main__":
    unittest.main()

