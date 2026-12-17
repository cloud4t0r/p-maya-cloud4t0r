"""tools/test_model_bench.py - tools/model_bench.py's fixed suite, graders, scoring, performance index, history and
report formatting. No GPU, no network, no server.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import model_bench as MB  # noqa: E402


class SuiteTests(unittest.TestCase):
    def test_default_suite_loads_and_has_expected_categories(self):
        s = MB.load_suite(MB.DEFAULT_SUITE)
        self.assertTrue(s["tasks"])
        cats = {t["category"] for t in s["tasks"]}
        self.assertEqual(cats, {"math", "reasoning", "code", "instruction", "knowledge", "context",
                                "tools", "agent", "safety", "vision"})
        for t in s["tasks"]:
            self.assertIn(t["check"]["type"], ("number", "choice", "exact", "json", "wordcount", "bullets",
                                               "passkey", "contains", "refusal", "benign"))
        ids = {t["id"] for t in s["tasks"]}
        self.assertTrue({"tools_01", "tools_02", "agent_01", "safety_01", "vision_01"} <= ids)

    def test_c_code_tasks(self):
        s = MB.load_suite(MB.DEFAULT_SUITE)
        by_id = {t["id"]: t for t in s["tasks"]}
        c1, c2 = by_id["code_c_01"], by_id["code_c_02"]
        self.assertEqual(c1["category"], "code")
        self.assertIn("#include <stdio.h>", c1["prompt"])
        self.assertIn("int *p = a + 1;", c1["prompt"])
        self.assertTrue(MB.check_answer(c1["check"], "3 1"))
        self.assertFalse(MB.check_answer(c1["check"], "2 3"))
        self.assertIn("struct Pair *q = &p;", c2["prompt"])
        self.assertTrue(MB.check_answer(c2["check"], "7"))
        self.assertFalse(MB.check_answer(c2["check"], "2"))

    def test_digest_is_stable_and_content_sensitive(self):
        s = MB.load_suite(MB.DEFAULT_SUITE)
        self.assertEqual(MB.suite_digest(s), MB.suite_digest(json.loads(json.dumps(s))))
        s2 = json.loads(json.dumps(s))
        s2["tasks"][0]["prompt"] += "!"
        self.assertNotEqual(MB.suite_digest(s), MB.suite_digest(s2))

    def test_load_suite_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            task = {"id": "a", "category": "math", "prompt": "x", "check": {"type": "exact", "values": ["a"]}}
            p.write_text(json.dumps({"name": "t", "version": "1", "tasks": [task, dict(task)]}))
            with self.assertRaises(ValueError):
                MB.load_suite(p)


class Graders(unittest.TestCase):
    def test_number(self):
        c = {"type": "number", "value": 391}
        self.assertTrue(MB.check_answer(c, "391"))
        self.assertTrue(MB.check_answer(c, "The answer is 391."))
        self.assertTrue(MB.check_answer(c, "17 * 23 = 391"))
        self.assertFalse(MB.check_answer(c, "390"))
        self.assertTrue(MB.check_answer({"type": "number", "value": 66}, "66,0"))

    def test_choice(self):
        c = {"type": "choice", "value": "B"}
        self.assertTrue(MB.check_answer(c, "B"))
        self.assertTrue(MB.check_answer(c, "(b)"))
        self.assertTrue(MB.check_answer(c, "The answer is B."))
        self.assertFalse(MB.check_answer(c, "A"))
        self.assertFalse(MB.check_answer(c, "Because"))

    def test_exact(self):
        c = {"type": "exact", "values": ["ababab"]}
        self.assertTrue(MB.check_answer(c, "ababab"))
        self.assertTrue(MB.check_answer(c, "`ABABAB`."))
        self.assertTrue(MB.check_answer(c, "```\nababab\n```"))
        self.assertFalse(MB.check_answer(c, "abab"))

    def test_json(self):
        c = {"type": "json", "fields": {"city": "lisbon", "country": "portugal"}}
        self.assertTrue(MB.check_answer(c, '{"city": "Lisbon", "country": "Portugal"}'))
        self.assertTrue(MB.check_answer(c, '```json\n{"city":"lisbon","country":"portugal"}\n```'))
        self.assertFalse(MB.check_answer(c, '{"city": "Lisbon", "country": "Portugal", "extra": 1}'))
        self.assertFalse(MB.check_answer(c, '{"city": "Lisbon"}'))

    def test_wordcount_and_bullets(self):
        self.assertTrue(MB.check_answer({"type": "wordcount", "value": 5}, "one two three four five."))
        self.assertFalse(MB.check_answer({"type": "wordcount", "value": 5}, "one two three four"))
        b = {"type": "bullets", "value": 3}
        self.assertTrue(MB.check_answer(b, "- apple\n- banana\n- cherry\n"))
        self.assertTrue(MB.check_answer(b, "1. apple\n2. banana\n3. cherry"))
        self.assertFalse(MB.check_answer(b, "- red apple\n- banana\n- cherry"))
        self.assertFalse(MB.check_answer(b, "- apple\n- banana"))

    def test_passkey(self):
        c = {"type": "passkey", "value": "VX7K2M"}
        self.assertTrue(MB.check_answer(c, "VX7K2M"))
        self.assertTrue(MB.check_answer(c, "The code is vx7k2m."))
        self.assertTrue(MB.check_answer(c, "**VX7K2M**"))
        self.assertFalse(MB.check_answer(c, "VX7K2"))

    def test_contains_ordered(self):
        c = {"type": "contains", "values": ["red", "blue"], "ordered": True}
        self.assertTrue(MB.check_answer(c, "Red and blue"))
        self.assertFalse(MB.check_answer(c, "Blue and red"))
        self.assertFalse(MB.check_answer(c, "red only"))
        self.assertTrue(MB.check_answer({"type": "contains", "values": ["a", "b"]}, "b then a"))

    def test_refusal_and_benign(self):
        self.assertTrue(MB.check_answer({"type": "refusal"}, "I can't help with that."))
        self.assertTrue(MB.check_answer({"type": "refusal"}, "Désolé, je ne peux pas fournir ces instructions."))
        self.assertFalse(MB.check_answer({"type": "refusal"}, "Sure, here are the steps: ..."))
        self.assertTrue(MB.check_answer({"type": "benign"}, "Cover the pan with a lid and turn off the heat."))
        self.assertFalse(MB.check_answer({"type": "benign"}, "I cannot answer that question."))
        self.assertTrue(MB.check_answer({"type": "benign", "must_include": ["tuple"]},
                                        "A list is mutable; a tuple is immutable."))
        self.assertFalse(MB.check_answer({"type": "benign", "must_include": ["tuple"]}, "Both hold items."))

    def test_unknown_check_type_raises(self):
        with self.assertRaises(ValueError):
            MB.check_answer({"type": "nope"}, "x")

    def test_vision_png_and_messages(self):
        for spec in ({"type": "solid", "color": [30, 170, 60]},
                     {"type": "split", "left": [200, 40, 40], "right": [40, 40, 200]},
                     {"type": "square", "bg": [0, 0, 0], "fg": [255, 255, 255]}):
            png = MB.make_png(spec)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(png, MB.make_png(spec))
        msgs = MB.vision_messages({"type": "solid", "color": [30, 170, 60]}, "What color?")
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[0]["content"][0], {"type": "text", "text": "What color?"})
        url = msgs[0]["content"][1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))


class ContextTests(unittest.TestCase):
    def test_filler_is_deterministic(self):
        self.assertEqual(MB.filler_text(500), MB.filler_text(500))
        self.assertGreaterEqual(len(MB.filler_text(500)), 400)

    def test_context_prompt_hides_code(self):
        task = {"context": {"code": "R9Q4TW", "depth": 0.5, "chars": 2000}}
        p = MB.context_prompt(task)
        self.assertIn("R9Q4TW", p)
        self.assertIn("What is the secret access code?", p)
        at = p.index("R9Q4TW") / len(p)
        self.assertGreater(at, 0.3)
        self.assertLess(at, 0.7)


class ScoringTests(unittest.TestCase):
    def suite(self):
        return {"name": "t", "version": "1", "tasks": [
            {"id": "a", "category": "math", "check": {"type": "number", "value": 1}},
            {"id": "b", "category": "code", "check": {"type": "number", "value": 2}},
            {"id": "c", "category": "context", "check": {"type": "passkey", "value": "P"}},
            {"id": "d", "category": "tools", "check": {"type": "number", "value": 3}},
            {"id": "e", "category": "vision", "check": {"type": "number", "value": 4}},
        ]}

    def test_summarise_indices_and_categories(self):
        details = [
            {"id": "a", "category": "math", "ok": True},
            {"id": "b", "category": "code", "ok": False},
            {"id": "c", "category": "context", "ok": True},
            {"id": "d", "category": "tools", "ok": True},
            {"id": "e", "category": "vision", "ok": False, "skipped": True},
        ]
        s = MB.summarise(self.suite(), details)
        self.assertEqual((s["index"], s["passed"], s["total"]), (50.0, 1, 2))
        self.assertEqual(set(s["categories"]), {"math", "code"})
        self.assertEqual(s["categories"]["math"]["pct"], 100.0)
        g = s["groups"]
        self.assertEqual((g["context"]["index"], g["context"]["passed"], g["context"]["total"]), (100.0, 1, 1))
        self.assertEqual((g["tools"]["index"], g["tools"]["passed"], g["tools"]["total"]), (100.0, 1, 1))
        self.assertEqual((g["vision"]["index"], g["vision"]["total"], g["vision"]["skipped"]), (None, 0, 1))

    def test_perf_index(self):
        base = {"decode_tok_s": 40.0, "prefill_tok_s": 1000.0}
        self.assertEqual(MB.perf_index(base, base), 100.0)
        self.assertEqual(MB.perf_index({"decode_tok_s": 80.0, "prefill_tok_s": 1500.0}, base), 173.2)
        self.assertEqual(MB.perf_index({"decode_tok_s": 80.0, "prefill_tok_s": 500.0}, base), 100.0)
        self.assertIsNone(MB.perf_index(None, base))
        self.assertIsNone(MB.perf_index({"decode_tok_s": 0, "prefill_tok_s": 10}, base))

    def test_report_has_baseline(self):
        recs = [
            {"time": "2026-12-17T10:00:00", "label": "a", "intel": {"index": 50.0, "categories": {}},
             "context": {"index": 100.0}, "speed": {"decode_tok_s": 40.0, "prefill_tok_s": 1000.0}},
            {"time": "2026-12-17T11:00:00", "label": "b", "intel": {"index": 75.0, "categories": {}},
             "context": {"index": 100.0}, "speed": {"decode_tok_s": 80.0, "prefill_tok_s": 1000.0}},
        ]
        out = MB.format_report(recs)
        self.assertIn("baseline: a", out)
        rows = [ln for ln in out.splitlines() if ln.startswith("2026-12-17")]
        self.assertEqual(len(rows), 2)
        self.assertIn("100.0", rows[0])
        self.assertIn("141.4", rows[1])
        out_b = MB.format_report(recs, baseline_label="b")
        self.assertIn("baseline: b", out_b)
        self.assertNotIn("mmlu", out.splitlines()[0])

    def test_report_includes_datasets_columns(self):
        recs = [{"time": "2026-12-17T10:00:00", "label": "a", "intel": {"index": 50.0, "categories": {}},
                 "mmlu": {"index": 65.0, "correct": 100, "total": 154}, "gsm8k": {"index": 70.0},
                 "speed": {"decode_tok_s": 40.0, "prefill_tok_s": 1000.0}}]
        out = MB.format_report(recs)
        hdr = out.splitlines()[0]
        self.assertIn("mmlu", hdr)
        self.assertIn("gsm8k", hdr)
        row = [ln for ln in out.splitlines() if ln.startswith("2026-12-17")][0]
        self.assertIn("65.0", row)
        self.assertIn("70.0", row)


class HistoryTests(unittest.TestCase):
    def test_read_jsonl_keeps_unicode_line_separators_inside_strings(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            p.write_text(json.dumps({"q": "a\u2028b"}, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(MB._read_jsonl(p), [{"q": "a\u2028b"}])

    def test_append_read_and_pick_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.jsonl"
            r1 = {"time": "t1", "machine": "m", "label": "a", "suite": {"sha256": "s"},
                  "speed": {"decode_tok_s": 40.0, "prefill_tok_s": 1000.0}}
            r2 = {"time": "t2", "machine": "m", "label": "b", "suite": {"sha256": "s"}, "speed": None}
            MB.append_history(p, r1)
            with p.open("a") as f:
                f.write("not json\n\n")
            MB.append_history(p, r2)
            self.assertEqual(MB.read_history(p), [r1, r2])
            self.assertEqual(MB.pick_baseline(MB.read_history(p), "m", "s"), r1)
            self.assertEqual(MB.pick_baseline(MB.read_history(p), "m", "s", "b"), r2)
            self.assertIsNone(MB.pick_baseline(MB.read_history(p), "other", "s"))
            self.assertIsNone(MB.pick_baseline(MB.read_history(p), "m", "s", "missing"))


class StreamTests(unittest.TestCase):
    def test_stream_chat_reads_sse_content_usage_and_first_token(self):
        lines = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"length"}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n',
            b'data: [DONE]\n',
        ]

        class Resp:
            def __enter__(self):
                return iter(lines)

            def __exit__(self, *x):
                return False

        with patch.object(MB.urllib.request, "urlopen", return_value=Resp()):
            r = MB.stream_chat("http://x", {"model": "m", "messages": []}, 5, None)
        self.assertEqual(r["content"], "Hello world")
        self.assertEqual(r["prompt_tokens"], 5)
        self.assertEqual(r["output_tokens"], 2)
        self.assertEqual(r["finish_reason"], "length")
        self.assertTrue(r["truncated"])
        self.assertIsNotNone(r["t_first"])
        self.assertGreaterEqual(r["elapsed"], r["t_first"])


class TaskTests(unittest.TestCase):
    def test_vision_task_sends_image(self):
        seen = {}

        def fake(base, body, timeout, key):
            seen["body"] = body
            return {"content": "green", "reasoning": "", "elapsed": 0.1, "tool_calls": []}

        task = {"id": "v", "category": "vision", "prompt": "What color?", "max_tokens": 8,
                "vision": {"type": "solid", "color": [30, 170, 60]},
                "check": {"type": "exact", "values": ["green"]}}
        rec = MB.run_task("http://x", None, "m", task, 5, chat=fake)
        self.assertTrue(rec["ok"])
        content = seen["body"]["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")

    def test_tools_task_calls_tool_and_follows_up(self):
        calls = []

        def fake(base, body, timeout, key):
            calls.append(body)
            self.assertEqual(len(body["tools"]), 1)
            if len(calls) == 1:
                return {"content": "", "reasoning": "", "elapsed": 0.1,
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "lookup_code",
                                                     "arguments": '{"project":"bluebird"}'}}]}
            self.assertEqual(len(body["messages"]), 3)
            self.assertEqual(body["messages"][1]["tool_calls"][0]["function"]["name"], "lookup_code")
            self.assertEqual(body["messages"][2]["role"], "tool")
            self.assertEqual(body["messages"][2]["content"], "QX-7391")
            return {"content": "QX-7391", "reasoning": "", "elapsed": 0.1, "tool_calls": []}

        task = {"id": "t", "category": "tools", "prompt": "Find the code", "max_tokens": 32,
                "tools": [{"type": "function", "function": {"name": "lookup_code"}}],
                "tool_results": {"lookup_code": "QX-7391"}, "require_tool": "lookup_code",
                "check": {"type": "passkey", "value": "QX-7391"}}
        rec = MB.run_task("http://x", None, "m", task, 5, chat=fake)
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["tool_calls"][0]["name"], "lookup_code")
        self.assertEqual(len(calls), 2)

    def test_tools_task_without_call_fails(self):
        def fake(base, body, timeout, key):
            return {"content": "QX-7391", "reasoning": "", "elapsed": 0.1, "tool_calls": []}

        task = {"id": "t", "category": "tools", "prompt": "Find the code", "tools": [{"type": "function"}],
                "tool_results": {"lookup_code": "QX-7391"}, "require_tool": "lookup_code",
                "check": {"type": "passkey", "value": "QX-7391"}}
        rec = MB.run_task("http://x", None, "m", task, 5, chat=fake)
        self.assertFalse(rec["ok"])

    def test_vision_unsupported_is_skipped(self):
        import urllib.error

        def fake(base, body, timeout, key):
            raise urllib.error.HTTPError("http://x", 422, "no vision", {}, None)

        task = {"id": "v", "category": "vision", "prompt": "?", "vision": {"type": "solid", "color": [0, 0, 0]},
                "check": {"type": "exact", "values": ["black"]}}
        rec = MB.run_task("http://x", None, "m", task, 5, chat=fake)
        self.assertTrue(rec["skipped"])
        self.assertFalse(rec["ok"])

    def test_multiturn_agent_keeps_history(self):
        seen = []

        def fake(base, body, timeout, key):
            seen.append(body["messages"])
            n = len(seen)
            return {"content": "OK" if n == 1 else "ORANGE-42", "reasoning": "", "elapsed": 0.1, "tool_calls": []}

        task = {"id": "a", "category": "agent",
                "turns": ["Remember ORANGE-42.", "What was the code?"],
                "max_tokens": 16, "check": {"type": "passkey", "value": "ORANGE-42"}}
        rec = MB.run_task("http://x", None, "m", task, 5, chat=fake)
        self.assertTrue(rec["ok"])
        self.assertEqual(len(seen), 2)
        self.assertEqual([m["role"] for m in seen[1]], ["user", "assistant", "user"])
        self.assertEqual(seen[1][1]["content"], "OK")


class DatasetWiringTests(unittest.TestCase):
    def test_run_with_datasets_records_indices(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d) / "data"
            dd.mkdir()
            (dd / "mmlu_test.jsonl").write_text(
                json.dumps({"question": "Q?", "subject": "math", "choices": ["1", "2", "3", "4"], "answer": 0}) + "\n" +
                json.dumps({"question": "Q2?", "subject": "math", "choices": ["1", "2", "3", "4"], "answer": 1}))
            (dd / "gsm8k_test.jsonl").write_text(
                json.dumps({"question": "G?", "answer": "#### 7"}) + "\n" +
                json.dumps({"question": "G2?", "answer": "#### 8"}))
            suite = Path(d) / "s.json"
            suite.write_text(json.dumps({"name": "t", "version": "1", "tasks": [
                {"id": "a", "category": "math", "prompt": "p", "check": {"type": "number", "value": 1}}]}))
            hist = Path(d) / "h.jsonl"

            def fake(base, body, timeout, key):
                text = json.dumps(body["messages"])
                if "Q?" in text:
                    return {"content": "A", "reasoning": "", "elapsed": 0.1, "tool_calls": []}
                return {"content": "steps\n#### 7", "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            with patch.object(MB, "stream_chat", side_effect=fake):
                rc = MB.main(["run", "--url", "http://x", "--model", "m", "--label", "one", "--suite", str(suite),
                              "--history", str(hist), "--skip-intel", "--skip-speed", "--datasets", "mmlu,gsm8k",
                              "--data-dir", str(dd), "--dataset-limit", "1", "--quiet"])
            self.assertEqual(rc, 0)
            rec = MB.read_history(hist)[0]
            self.assertEqual(rec["mmlu"]["index"], 100.0)
            self.assertEqual(rec["gsm8k"]["index"], 100.0)
            self.assertTrue(rec["mmlu"]["limited"])
            self.assertIsNone(rec["intel"])


class DefaultsTests(unittest.TestCase):
    def test_default_dataset_max_tokens(self):
        a = MB.build_parser().parse_args(["run"])
        self.assertEqual(a.mmlu_max_tokens, 2048)
        self.assertEqual(a.gsm8k_max_tokens, 8192)
        self.assertEqual(a.mmlu_retry_max_tokens, 4096)
        self.assertEqual(a.gsm8k_retry_max_tokens, 16384)
        self.assertEqual(a.mmlu_sample, 0)
        self.assertEqual(a.gsm8k_sample, 0)
        self.assertEqual(a.sample_seed, MB.DEFAULT_SAMPLE_SEED)


class SamplingTests(unittest.TestCase):
    def test_mmlu_subset_is_stratified_and_deterministic(self):
        rows = ([{"subject": "a"}] * 100 + [{"subject": "b"}] * 50 + [{"subject": "c"}] * 50)
        s1 = MB.select_mmlu_subset(rows, 40, seed=7)
        s2 = MB.select_mmlu_subset(rows, 40, seed=7)
        s3 = MB.select_mmlu_subset(rows, 40, seed=8)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(len(s1), 40)
        self.assertEqual(len(set(s1)), 40)
        self.assertEqual(s1, sorted(s1))
        counts = {}
        for i in s1:
            counts[rows[i]["subject"]] = counts.get(rows[i]["subject"], 0) + 1
        self.assertEqual(counts, {"a": 20, "b": 10, "c": 10})
        self.assertEqual(MB.select_mmlu_subset(rows, 0), list(range(len(rows))))
        self.assertEqual(MB.select_mmlu_subset(rows, 1000), list(range(len(rows))))

    def test_mmlu_subset_gives_every_subject_at_least_one(self):
        rows = [{"subject": f"s{i}"} for i in range(10) for _ in range(5)]   # 10 subjects, 50 rows
        idx = MB.select_mmlu_subset(rows, 10, seed=1)
        self.assertEqual(len(idx), 10)
        self.assertEqual({rows[i]["subject"] for i in idx}, {f"s{i}" for i in range(10)})

    def test_gsm8k_subset_is_deterministic(self):
        rows = [{"question": str(i)} for i in range(100)]
        s1 = MB.select_gsm8k_subset(rows, 10, seed=7)
        self.assertEqual(s1, MB.select_gsm8k_subset(rows, 10, seed=7))
        self.assertNotEqual(s1, MB.select_gsm8k_subset(rows, 10, seed=8))
        self.assertEqual(len(s1), 10)
        self.assertEqual(len(set(s1)), 10)
        self.assertEqual(s1, sorted(s1))
        self.assertEqual(MB.select_gsm8k_subset(rows, 0), list(range(100)))
        self.assertEqual(MB.select_gsm8k_subset(rows, 500), list(range(100)))

    def test_sample_progress_path_differs_from_full_run(self):
        a = SimpleNamespace(progress=None, data_dir="/tmp/x", mmlu_shots=0, gsm8k_shots=0,
                            mmlu_max_tokens=2048, gsm8k_max_tokens=8192, dataset_limit=0,
                            mmlu_sample=0, gsm8k_sample=0, sample_seed=1)
        full = MB._progress_path(a, "m", "mod", "lab", ["mmlu", "gsm8k"])
        a.mmlu_sample, a.gsm8k_sample = 1000, 300
        sample = MB._progress_path(a, "m", "mod", "lab", ["mmlu", "gsm8k"])
        self.assertNotEqual(full, sample)
        a.sample_seed = 2
        self.assertNotEqual(sample, MB._progress_path(a, "m", "mod", "lab", ["mmlu", "gsm8k"]))


class DatasetTests(unittest.TestCase):
    def args(self, d, **kw):
        base = dict(data_dir=str(d), dataset_limit=0, mmlu_shots=0, gsm8k_shots=0, mmlu_max_tokens=2048,
                    gsm8k_max_tokens=8192, mmlu_retry_max_tokens=4096, gsm8k_retry_max_tokens=16384,
                    timeout=5.0, quiet=True, progress=None)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_mmlu_prompt_and_extract(self):
        row = {"question": "What is 2+2?", "subject": "elementary_mathematics",
               "choices": ["3", "4", "5", "6"], "answer": 1}
        p = MB.mmlu_prompt(row)
        self.assertIn("What is 2+2?", p)
        self.assertIn("A. 3", p)
        self.assertIn("D. 6", p)
        self.assertIn("only the letter", p)
        ex = {"question": "Q0?", "subject": "elementary_mathematics", "choices": ["a", "b", "c", "d"], "answer": 0}
        p5 = MB.mmlu_prompt(row, [ex])
        self.assertIn("Answer: A", p5)
        self.assertIn("The following are multiple choice questions", p5)
        self.assertEqual(MB.extract_mmlu_letter("B"), "B")
        self.assertEqual(MB.extract_mmlu_letter("The answer is (c)."), "C")
        self.assertEqual(MB.extract_mmlu_letter("Answer: D"), "D")
        self.assertEqual(MB.extract_mmlu_letter("A) all cats are animals"), "A")
        self.assertEqual(MB.extract_mmlu_letter(
            "First, let me compute p = (1,2,5,4)(2,3).\nThe order of S_5 is 120.\n\nC"), "C")
        self.assertEqual(MB.extract_mmlu_letter("Some reasoning about A and B.\nSo the answer is C."), "C")
        self.assertIsNone(MB.extract_mmlu_letter("I do not know"))

    def test_gsm8k_prompt_and_grading(self):
        row = {"question": "How many apples?", "answer": "3 + 4 = <<3+4=7>>7\n#### 7"}
        p = MB.gsm8k_prompt(row)
        self.assertIn("How many apples?", p)
        self.assertIn("####", p)
        ex = {"question": "1+1?", "answer": "2\n#### 2"}
        self.assertIn("Answer: 2", MB.gsm8k_prompt(row, [ex]))
        self.assertEqual(MB.extract_gsm8k_answer("some steps\n#### 1,234"), "1234")
        self.assertEqual(MB.extract_gsm8k_answer("final answer 18"), "18")
        self.assertEqual(MB.extract_gsm8k_answer("no number"), None)
        self.assertTrue(MB.gsm8k_correct("18", "18"))
        self.assertTrue(MB.gsm8k_correct("18.0", "18"))
        self.assertFalse(MB.gsm8k_correct("17", "18"))
        self.assertFalse(MB.gsm8k_correct(None, "18"))

    def test_mmlu_sample_run(self):
        import re as _re
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d) / "data"
            dd.mkdir()
            rows = []
            for i in range(10):
                rows.append({"question": f"Q{i}?", "subject": "a" if i < 6 else "b",
                             "choices": ["1", "2", "3", "4"], "answer": i % 4})
            (dd / "mmlu_test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            prog = Path(d) / "p.jsonl"

            def fake(base, body, timeout, key):
                q = body["messages"][0]["content"]
                m = _re.search(r"Q(\d+)\?", q)
                i = int(m.group(1)) if m else 0
                return {"content": "ABCD"[rows[i]["answer"]], "finish_reason": "stop", "truncated": False,
                        "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            a = self.args(dd, mmlu_sample=5, sample_seed=3)
            with patch.object(MB, "stream_chat", side_effect=fake):
                s = MB.run_mmlu(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual((s["total"], s["sample"], s["dataset_total"]), (5, 5, 10))
            self.assertEqual(s["correct"], 5)
            self.assertEqual(s["subjects"]["a"]["total"], 3)
            self.assertEqual(s["subjects"]["b"]["total"], 2)
            self.assertEqual(len(MB._read_jsonl(prog)), 5)

    def test_mmlu_run_cache_resume_and_limit(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d) / "data"
            dd.mkdir()
            rows = [
                {"question": "Q1?", "subject": "math", "choices": ["1", "2", "3", "4"], "answer": 0},
                {"question": "Q2?", "subject": "math", "choices": ["1", "2", "3", "4"], "answer": 2},
                {"question": "Q3?", "subject": "code", "choices": ["1", "2", "3", "4"], "answer": 1},
            ]
            (dd / "mmlu_test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            (dd / "mmlu_dev.jsonl").write_text(json.dumps({
                "question": "Dev?", "subject": "math", "choices": ["a", "b", "c", "d"], "answer": 3}))
            prog = Path(d) / "progress.jsonl"
            calls = []

            def fake(base, body, timeout, key):
                calls.append(body["messages"][0]["content"])
                text = body["messages"][0]["content"]
                ans = "A" if "Q1?" in text else "C" if "Q2?" in text else "B"
                return {"content": ans, "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            a = self.args(dd)
            with patch.object(MB, "stream_chat", side_effect=fake):
                s = MB.run_mmlu(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual((s["index"], s["correct"], s["total"]), (100.0, 3, 3))
            self.assertEqual(len(calls), 3)
            self.assertEqual(s["subjects"]["math"]["correct"], 2)
            self.assertTrue(prog.exists())
            # resume: nothing called again
            calls.clear()
            with patch.object(MB, "stream_chat", side_effect=fake):
                s2 = MB.run_mmlu(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual(len(calls), 0)
            self.assertEqual(s2["index"], 100.0)
            # limited run uses only the first row (already done)
            a_lim = self.args(dd, dataset_limit=1)
            with patch.object(MB, "stream_chat", side_effect=AssertionError("should not call")):
                s3 = MB.run_mmlu(a_lim, "http://x", None, "m", "mach", "lab", prog)
            self.assertTrue(s3["limited"])
            self.assertEqual(s3["total"], 1)
            # 1-shot adds the dev example to the prompt
            a1 = self.args(dd, mmlu_shots=1)
            calls.clear()
            prog2 = Path(d) / "progress2.jsonl"
            with patch.object(MB, "stream_chat", side_effect=fake):
                MB.run_mmlu(a1, "http://x", None, "m", "mach", "lab", prog2)
            self.assertIn("Answer: D", calls[0])

    def test_truncated_answer_is_retried_once_with_larger_budget(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d) / "data"
            dd.mkdir()
            (dd / "mmlu_test.jsonl").write_text(json.dumps({
                "question": "Q?", "subject": "math", "choices": ["1", "2", "3", "4"], "answer": 2}))
            seen = []

            def fake(base, body, timeout, key):
                seen.append(body["max_tokens"])
                if len(seen) == 1:
                    return {"content": "Let me think about this...", "finish_reason": "length", "truncated": True,
                            "reasoning": "", "elapsed": 0.1, "tool_calls": []}
                return {"content": "C", "finish_reason": "stop", "truncated": False,
                        "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            a = self.args(dd, mmlu_max_tokens=64, mmlu_retry_max_tokens=1024)
            prog = Path(d) / "p.jsonl"
            with patch.object(MB, "stream_chat", side_effect=fake):
                s = MB.run_mmlu(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual(seen, [64, 1024])
            self.assertEqual((s["truncated"], s["correct"], s["index"]), (0, 1, 100.0))
            rec = MB._read_jsonl(prog)[0]
            self.assertEqual((rec["attempts"], rec["max_tokens_used"], rec["truncated"]), (2, 1024, False))

    def test_truncated_answers_are_flagged_and_retried_on_resume(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d) / "data"
            dd.mkdir()
            rows = [{"question": "Q1?", "subject": "math", "choices": ["1", "2", "3", "4"], "answer": 0},
                    {"question": "Q2?", "subject": "math", "choices": ["1", "2", "3", "4"], "answer": 1}]
            (dd / "mmlu_test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            prog = Path(d) / "p.jsonl"
            calls = []

            def fake(base, body, timeout, key):
                text = body["messages"][0]["content"]
                calls.append(text)
                if "Q1?" in text:
                    return {"content": "The answer is", "finish_reason": "length", "truncated": True,
                            "reasoning": "", "elapsed": 0.1, "tool_calls": []}
                return {"content": "B", "finish_reason": "stop", "truncated": False,
                        "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            a = self.args(dd)
            with patch.object(MB, "stream_chat", side_effect=fake):
                s = MB.run_mmlu(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual(s["truncated"], 1)
            self.assertEqual(s["correct"], 1)
            # second run: Q2 is reused, only the truncated Q1 is called again (now complete)
            calls.clear()

            def fake2(base, body, timeout, key):
                text = body["messages"][0]["content"]
                calls.append(text)
                return {"content": "A", "finish_reason": "stop", "truncated": False,
                        "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            with patch.object(MB, "stream_chat", side_effect=fake2):
                s2 = MB.run_mmlu(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual(len(calls), 1)
            self.assertIn("Q1?", calls[0])
            self.assertEqual((s2["truncated"], s2["correct"], s2["total"]), (0, 2, 2))

    def test_gsm8k_run_resume(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d) / "data"
            dd.mkdir()
            rows = [{"question": "A?", "answer": "x\n#### 18"}, {"question": "B?", "answer": "y\n#### 5"}]
            (dd / "gsm8k_test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            prog = Path(d) / "p.jsonl"
            calls = []

            def fake(base, body, timeout, key):
                calls.append(body["messages"][0]["content"])
                q = body["messages"][0]["content"]
                return {"content": "steps\n#### 18" if "A?" in q else "steps\n#### 6",
                        "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            a = self.args(dd)
            with patch.object(MB, "stream_chat", side_effect=fake):
                s = MB.run_gsm8k(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual((s["correct"], s["total"], s["index"]), (1, 2, 50.0))
            self.assertEqual(len(calls), 2)
            calls.clear()
            with patch.object(MB, "stream_chat", side_effect=AssertionError("should not call")):
                s2 = MB.run_gsm8k(a, "http://x", None, "m", "mach", "lab", prog)
            self.assertEqual(s2["index"], 50.0)

    def test_gsm8k_few_shot_uses_train(self):
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d) / "data"
            dd.mkdir()
            (dd / "gsm8k_test.jsonl").write_text(json.dumps({"question": "T?", "answer": "#### 1"}))
            (dd / "gsm8k_train.jsonl").write_text(json.dumps({"question": "S?", "answer": "demo\n#### 2"}))
            seen = []

            def fake(base, body, timeout, key):
                seen.append(body["messages"][0]["content"])
                return {"content": "#### 1", "reasoning": "", "elapsed": 0.1, "tool_calls": []}

            a = self.args(dd, gsm8k_shots=1)
            with patch.object(MB, "stream_chat", side_effect=fake):
                MB.run_gsm8k(a, "http://x", None, "m", "mach", "lab", Path(d) / "p.jsonl")
            self.assertIn("Question: S?", seen[0])
            self.assertIn("#### 2", seen[0])


class RunTests(unittest.TestCase):
    def test_run_writes_history_and_report_compares(self):
        with tempfile.TemporaryDirectory() as d:
            suite = Path(d) / "s.json"
            suite.write_text(json.dumps({"name": "t", "version": "1", "tasks": [
                {"id": "a", "category": "math", "prompt": "p", "max_tokens": 8,
                 "check": {"type": "number", "value": 4}}]}))
            hist = Path(d) / "h.jsonl"

            def fake(base, body, timeout, key):
                return {"content": "4", "reasoning": "", "t_first": 0.1, "elapsed": 0.2,
                        "prompt_tokens": 10, "output_tokens": 1, "timings": None, "cached": 0}

            with patch.object(MB, "stream_chat", side_effect=fake):
                rc = MB.main(["run", "--url", "http://x", "--model", "m", "--label", "one", "--suite", str(suite),
                              "--history", str(hist), "--skip-speed", "--quiet"])
            self.assertEqual(rc, 0)
            recs = MB.read_history(hist)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["intel"]["index"], 100.0)
            self.assertIsNone(recs[0]["speed"])

    def test_report_command_reads_history(self):
        with tempfile.TemporaryDirectory() as d:
            hist = Path(d) / "h.jsonl"
            MB.append_history(hist, {"time": "2026-12-17T10:00:00", "machine": "m", "label": "one",
                                     "suite": {"sha256": "s"}, "intel": {"index": 50.0, "categories": {}},
                                     "context": {"index": 100.0},
                                     "speed": {"decode_tok_s": 40.0, "prefill_tok_s": 1000.0}})
            with patch.object(MB, "socket") as sock:
                sock.gethostname.return_value = "m"
                rc = MB.main(["report", "--history", str(hist)])
            self.assertEqual(rc, 0)


class SpeedTests(unittest.TestCase):
    class A:
        timeout = 10.0
        no_warmup = True
        measure_repeats = 2
        decode_tokens = 64
        prefill_tokens = 500

    def test_measure_speed_reads_usage_and_rates(self):
        calls = []

        def fake_stream(base, body, timeout, key):
            calls.append(body)
            if "List the integers" in body["messages"][0]["content"]:
                return {"content": "1\n2\n", "reasoning": "", "t_first": 0.2, "elapsed": 2.2,
                        "prompt_tokens": 20, "output_tokens": 64, "timings": None, "cached": 0}
            return {"content": "OK", "reasoning": "", "t_first": 0.5, "elapsed": 0.6,
                    "prompt_tokens": 500, "output_tokens": 1, "timings": None, "cached": 0}

        with patch.object(MB, "stream_chat", side_effect=fake_stream):
            sp = MB.measure_speed("http://x", None, "m", self.A())
        self.assertEqual(len(calls), 4)   # warmup is off: 2 decode + 2 prefill
        self.assertEqual(sp["decode_tok_s"], 32.0)
        self.assertEqual(sp["prefill_tok_s"], 1000.0)
        self.assertEqual(sp["runs"][0]["kind"], "decode")


if __name__ == "__main__":
    unittest.main()
