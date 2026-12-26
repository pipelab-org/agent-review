# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Logical passes over bounded sections: cumulative allowance, ledger, receipts and tamper checks."""
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import review_engine as e, review_jobs as jobs, review_sections as s
from scripts.test_review_engine import EMPTY as EMPTY_BUNDLE, POLICY, finding, receipt

SMALL = dict(POLICY, max_model_tokens=40_000, max_output_tokens=16_000)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Repo(unittest.TestCase):
    """A real repository whose change needs several sections under the small fixture allowance."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        (self.root / "writer.py").write_text("def write(state):\n    return state\n")
        (self.root / "reader.py").write_text("def read(state):\n    return state\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")
        (self.root / "writer.py").write_text("def write(state):\n    return None  # drops state\n" + "# note\n" * 4000)
        (self.root / "reader.py").write_text("def read(state):\n    return state['key']  # assumes state\n" + "# note\n" * 4000)
        self.git("add", ".")
        self.git("commit", "-qm", "head")
        self.head = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True).strip()

    def bundle(self, settings=SMALL, **kwargs):
        return e.build_bundle(self.root, self.head, self.base, settings, instructions="Review correctness.", **kwargs)


def section_receipt(strategy, turns=2, cost=0.5):
    r = receipt(strategy)
    r.update(turns=turns, cost_usd=cost, files_opened=["writer.py"])
    return r


class AllowanceTests(unittest.TestCase):
    def test_every_stage_gets_the_full_turn_limit(self):
        # No turn reserve and no carry-over: sections cannot starve consolidation.
        for maximum, count in ((80, 3), (80, 5), (30, 10), (80, 1)):
            allowance = e.Allowance(dict(POLICY, max_turns=maximum))
            for index in range(count):
                call = allowance.for_stage(index, count)
                self.assertEqual(maximum, call["max_turns"])
                self.assertEqual(maximum, allowance.suggested_turns())
                allowance.charge(section_receipt("bundle", turns=maximum, cost=0.01))

    def test_consolidation_keeps_full_turns_after_heavy_sections(self):
        allowance = e.Allowance(dict(POLICY, max_turns=80))
        self.assertEqual(80, allowance.for_stage(0, 3)["max_turns"])
        allowance.charge(section_receipt("bundle", turns=44, cost=0.1))
        self.assertEqual(80, allowance.for_stage(1, 3)["max_turns"])
        allowance.charge(section_receipt("bundle", turns=70, cost=0.1))
        final = allowance.for_stage(2, 3)
        self.assertEqual(80, final["max_turns"])
        self.assertEqual(80, allowance.suggested_turns())

    def test_small_turn_limits_are_not_rejected_by_a_reserve(self):
        for provider, count, maximum in (("claude", 1, 2), ("claude", 3, 2), ("codex", 3, 1)):
            settings = dict(POLICY, provider=provider, max_turns=maximum)
            self.assertEqual(maximum, e.Allowance(settings).for_stage(0, count)["max_turns"])

    def test_budget_shrinks_but_turns_and_time_do_not_and_totals_are_verified(self):
        clock = Clock()
        allowance = e.Allowance(POLICY, clock)
        first = allowance.remaining()
        self.assertEqual((10, 5.0, 300), (first["max_turns"], first["max_budget_usd"], first["ai_timeout"]))
        allowance.charge(section_receipt("bundle", turns=4, cost=1.25))
        clock.now += 60
        second = allowance.remaining()
        self.assertEqual((10, 3.75, 300), (second["max_turns"], second["max_budget_usd"], second["ai_timeout"]))
        with self.assertRaisesRegex(e.BudgetLimitAbort, "cumulative review_depth max_budget_usd"):
            allowance.charge(section_receipt("bundle", turns=1, cost=4.0))

    def test_exhausted_budget_stops_before_another_launch(self):
        allowance = e.Allowance(POLICY)
        allowance.remaining()
        allowance.charge(section_receipt("bundle", turns=1, cost=5.0))
        with self.assertRaisesRegex(e.BudgetLimitAbort, "max_budget_usd across its sections"):
            allowance.remaining()

    def test_a_receipt_over_max_turns_is_a_turn_abort(self):
        allowance = e.Allowance(POLICY)
        allowance.charge(section_receipt("bundle", turns=10, cost=0.1))      # exactly the limit is allowed
        with self.assertRaises(e.TurnLimitAbort):
            allowance.charge(section_receipt("bundle", turns=11, cost=0.1))

    def test_turns_and_time_never_exhaust_across_invocations(self):
        clock = Clock()
        allowance = e.Allowance(POLICY, clock)
        for _ in range(5):
            self.assertEqual((10, 300), tuple(allowance.remaining()[k] for k in ("max_turns", "ai_timeout")))
            allowance.charge(section_receipt("bundle", turns=10, cost=0.1))
            clock.now += 1000                   # long after any former pass-wide deadline
        self.assertEqual(300, allowance.remaining()["ai_timeout"])


class PassTests(Repo):
    def test_reject_spending_future_turns(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=80, max_budget_usd=50.0)
        calls = []
        def overrun(current, *args):
            calls.append(current["max_turns"])
            return {"output": {"findings": [], "questions": []},
                    "receipt": section_receipt("bundle", turns=current["max_turns"] + 1)}
        with self.assertRaises(e.IncompleteReviewAbort) as stop:
            e.run_pass(policy, bundle, "bundle", self.root, overrun)
        self.assertEqual(1, len(calls))
        self.assertEqual(80, calls[0])          # the full per-invocation limit, no reserve
        self.assertEqual(0, stop.exception.progress["completed"])
        self.assertEqual("turn_limit", stop.exception.reason)
        records = e.run_pass(policy, bundle, "bundle", self.root, self.invoke_factory())
        records[0]["receipt"]["turns"] = policy["max_turns"] + 1
        with self.assertRaises(e.TurnLimitAbort):
            e.validate_prefix(records, policy, bundle, "bundle", True)

    def test_budget_is_cumulative_and_turns_are_per_invocation_for_later_prompts(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=1.0)
        calls = []
        steps = e.pass_checkpoints(policy, bundle, "bundle", self.root, self.invoke_factory(record=calls))
        first, second = next(steps), next(steps)
        stages = len(bundle["sections"]) + 1
        self.assertIn(f"Aim for {100 // (stages - 1)} turns including output", calls[1]["prompt"])
        self.assertEqual([100, 100], [c["settings"]["max_turns"] for c in calls])
        self.assertEqual(0.5, calls[1]["settings"]["max_budget_usd"])
        with self.assertRaises(e.IncompleteReviewAbort) as stopped:
            next(steps)
        self.assertEqual("budget_limit", e.reliability.reason(stopped.exception))
        self.assertEqual(2, len(calls))
        e.validate_prefix([first, second], policy, bundle, "bundle", True)

    def test_checkpoint_resume_keeps_the_same_budget_and_binds_the_plan(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        calls = []
        checkpoints = e.pass_checkpoints(policy, bundle, "bundle", self.root, self.invoke_factory(record=calls))
        first = next(checkpoints)
        count = len(bundle["sections"])
        self.assertIn(f"Aim for {100 // (count + 1)} turns", calls[0]["prompt"])
        second = next(checkpoints)
        self.assertEqual([0, 1], [first["section"], second["section"]])
        stages = len(bundle["sections"]) + 1
        self.assertEqual(100, calls[1]["settings"]["max_turns"])
        self.assertIn(f"Aim for {100 // count} turns", calls[1]["prompt"])
        bundle["head"] = "e" * 40
        with self.assertRaisesRegex(e.IncompleteReviewAbort, "checkpoint"):
            next(checkpoints)
        self.assertEqual(2, len(calls))
        self.assertEqual([], list(checkpoints))

    def test_wrong_strategy_never_becomes_a_checkpoint(self):
        calls = []
        with self.assertRaises(e.IncompleteReviewAbort) as stopped:
            e.run_pass(dict(SMALL, max_turns=80), self.bundle(), "callers", self.root, self.invoke_factory(record=calls))
        self.assertEqual(0, stopped.exception.progress["completed"])
        self.assertEqual(1, len(calls))

    def test_exhausted_checkpoint_cannot_relaunch_or_issue_a_receipt(self):
        bundle = self.bundle()
        calls = []
        policy = dict(SMALL, max_turns=3, max_budget_usd=50.0)
        native = self.invoke_factory(record=calls)
        def invoke(*args):
            answer = native(*args)
            answer["receipt"]["turns"] = 3 if len(calls) == 1 else 4
            return answer
        checkpoints = e.pass_checkpoints(policy, bundle, "bundle", self.root, invoke)
        first = next(checkpoints)
        with self.assertRaises(e.IncompleteReviewAbort):
            next(checkpoints)
        self.assertEqual([], list(checkpoints))
        self.assertEqual([3, 3], [c["settings"]["max_turns"] for c in calls])
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(e.combine_results(policy, [("bundle", [first])]), policy, bundle, prompts=True)

    def test_section_turn_exhaustion_keeps_the_reason_and_completed_counters(self):
        bundle = self.bundle()
        self.assertGreater(len(bundle["sections"]), 1)
        policy = dict(SMALL, max_turns=3 * (len(bundle["sections"]) + 1), max_budget_usd=50.0)
        calls = []
        native = self.invoke_factory(record=calls)
        def invoke(*args):
            if calls:
                raise e.TurnLimitAbort("turn limit")
            return native(*args)
        with self.assertRaises(e.IncompleteReviewAbort) as caught:
            e.run_pass(policy, bundle, "bundle", self.root, invoke)
        diagnostic = e.reliability.diagnostic(caught.exception)
        self.assertEqual("turn_limit", diagnostic["reason"])
        self.assertEqual({"strategy": "bundle", "completed": 1, "total": len(bundle["sections"]) + 1},
                         diagnostic["progress"])

    def invoke_factory(self, outputs=None, record=None, strategy="bundle"):
        outputs = outputs or {}
        calls = record if record is not None else []

        def invoke(current, prompt, schema, validator, key):
            calls.append({"settings": current, "prompt": prompt, "schema": schema, "key": key})
            number = len(calls) - 1
            output = outputs.get(number, {"findings": [], "questions": []})
            if key == "output":
                return {"output": output, "receipt": section_receipt(strategy)}
            return {"findings": output["findings"], "receipt": section_receipt(strategy)}
        return invoke

    def test_every_section_then_a_cross_section_stage_share_budget_but_not_turns_or_time(self):
        bundle = self.bundle()
        count = len(bundle["sections"])
        self.assertGreater(count, 1)
        calls = []
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        progress = []
        records = e.run_pass(policy, bundle, "bundle", self.root, self.invoke_factory(record=calls),
                             progress=lambda *event: progress.append(event))
        expected = [(state, "section", index, count) for index in range(count) for state in ("started", "processed")]
        expected += [(state, "consolidation", None, count) for state in ("started", "processed")]
        self.assertEqual(expected, progress)
        self.assertEqual(count + 1, len(calls))
        self.assertEqual(["section"] * count + ["consolidation"], [r["kind"] for r in records])
        self.assertEqual(list(range(count)) + [None], [r["section"] for r in records])
        # Remaining native allowances shrink by exactly what earlier results used.
        self.assertEqual([100] * (count + 1), [c["settings"]["max_turns"] for c in calls])
        self.assertEqual([300] * (count + 1), [c["settings"]["ai_timeout"] for c in calls])
        self.assertEqual([50.0 - 0.5 * i for i in range(count + 1)], [c["settings"]["max_budget_usd"] for c in calls])
        self.assertEqual({"section"}, {r["schema"] for r in records[:-1]})
        self.assertEqual(["output"] * count + ["findings"], [c["key"] for c in calls])
        self.assertIs(e.SECTION_SCHEMA, calls[0]["schema"])
        self.assertIs(e.OUTPUT_SCHEMA, calls[-1]["schema"])
        self.assertIn("Aim for 100 turns including output", calls[-1]["prompt"])
        for call in calls:
            self.assertIn(f"Target {policy['ai_timeout']}s and "
                          f"{policy['max_output_tokens']} generated tokens including reasoning.", call["prompt"])
        self.assertNotIn("Time left may be shorter.", calls[-1]["prompt"])
        for call in calls[:count]:
            self.assertIn("Read this pass's cross-section ledger", call["prompt"])
        for key in ("ai_timeout", "max_output_tokens"):
            altered = dict(policy, **{key: policy[key] + count + 1})
            with self.assertRaises(e.ReviewAbort):
                e.validate_prefix(records[:1], altered, bundle, "bundle", True)
        # Each section's prompt carries only that section's blocks.
        for index, call in enumerate(calls[:count]):
            segments = bundle["sections"][index]["segments"]
            self.assertIn(f"section {index + 1} of {count}", call["prompt"])
            self.assertEqual(len(segments), call["prompt"].count("File metadata: "))
        validated = e.combine_results(policy, [("bundle", records)])
        policy_one = dict(policy, passes=["bundle"])
        e.validate_result(validated, policy_one, bundle, prompts=True)

    def test_progress_failure_is_best_effort_and_a_stopped_section_is_not_processed(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        events = []
        calls = []
        native = self.invoke_factory(record=calls)
        def invoke(*args):
            if calls:
                raise e.ReviewAbort("Provider stopped")
            return native(*args)
        with self.assertRaises(e.IncompleteReviewAbort):
            e.run_pass(policy, bundle, "bundle", self.root, invoke,
                       progress=lambda *event: events.append(event))
        count = len(bundle["sections"])
        self.assertEqual([("started", "section", 0, count), ("processed", "section", 0, count),
                          ("started", "section", 1, count)], events)
        def broken(*_):
            raise OSError("SECRET-progress-error")
        with patch("builtins.print") as log:
            records = e.run_pass(policy, bundle, "bundle", self.root, self.invoke_factory(), progress=broken)
        self.assertEqual(count + 1, len(records))
        self.assertNotIn("SECRET-progress-error", str(log.call_args_list))

    def test_an_unwritable_diagnostic_stream_never_stops_a_pass(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        class Closed:
            def write(self, *_):
                raise OSError("stream closed")
            flush = write
        def broken(*_):
            raise OSError("progress failed")
        with patch("sys.stderr", Closed()):
            records = e.run_pass(policy, bundle, "bundle", self.root, self.invoke_factory(), progress=broken)
        self.assertEqual(len(bundle["sections"]) + 1, len(records))

    def test_both_default_strategies_cover_all_sections_independently(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        seen = {}
        for strategy in policy["passes"]:
            calls = []
            seen[strategy] = e.run_pass(policy, bundle, strategy, self.root, self.invoke_factory(record=calls, strategy=strategy))
            self.assertEqual(len(bundle["sections"]) + 1, len(calls))
        self.assertEqual({r["section"] for r in seen["bundle"]}, {r["section"] for r in seen["callers"]})
        self.assertNotEqual(seen["bundle"][0]["prompt_sha256"], seen["callers"][0]["prompt_sha256"])
        # Each pass keeps its own ledger and its own allowance.
        self.assertEqual(sorted(bundle.store.ledger(s).name for s in policy["passes"]),
                         sorted(p.name for p in (bundle.store.directory / "ledger").iterdir()))

    def test_consolidation_evidence(self):
        (self.root / "helper.py").write_text("def helper(): return 1234567" + chr(10))
        self.git("add", ".")
        self.git("commit", "-qm", "helper")
        self.head = self.git("rev-parse", "HEAD")
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        calls = []
        questions = [{"path": name, "question": "Is state carried?"}
                     for name in ("helper.py", "helper.py", "writer.py", "other.py")]
        records = e.run_pass(policy, bundle, "bundle", self.root, self.invoke_factory(
            {0: {"findings": [], "questions": questions}}, calls))
        final = calls[-1]["prompt"]
        self.assertEqual(1, final.count("+def helper(): return 1234567"))
        self.assertNotIn("+    return None  # drops state", final)
        e.validate_prefix(records, policy, bundle, "bundle", True)
        index = next(i for i, f in enumerate(bundle["files"]) if f["path"] == "helper.py")
        path = bundle.store.patch(index)
        path.write_bytes(path.read_bytes().replace(b"1234567", b"7654321"))
        with self.assertRaises(e.ReviewAbort):
            e.validate_prefix(records, policy, bundle, "bundle", True)

    def test_question_patch_must_match_the_admitted_digest(self):
        (self.root / "helper.py").write_text("def helper(): return 1234567" + chr(10))
        self.git("add", ".")
        self.git("commit", "-qm", "helper")
        self.head = self.git("rev-parse", "HEAD")
        bundle = self.bundle()
        ledger = e.Ledger()
        ledger.add(0, {"findings": [], "questions": [{"path": "helper.py", "question": "Is state carried?"}]})
        index = next(i for i, f in enumerate(bundle["files"]) if f["path"] == "helper.py")
        path = bundle.store.patch(index)
        path.write_bytes(path.read_bytes().replace(b"1234567", b"7654321"))
        with self.assertRaises(e.ReviewAbort):
            e.question_patches(bundle, ledger, 1, 10 ** 9)

    def test_supplied_patches_do_not_shrink_the_question_allowance(self):
        bundle = self.bundle()
        ledger = e.Ledger()
        question = {"path": "reader.py", "question": "Does the reader tolerate a writer that drops state?"}
        ledger.add(0, {"findings": [], "questions": [question]})
        turns = 4
        meta = ledger.meta()
        # Ceiling is the previously shipped consolidation note: patches may use only
        # bytes this text does not already spend, and must not push a fitting question out.
        previous = (f"This is the final cross-section stage of the same pass over one change that was reviewed in {len(bundle['sections'])} "
                    "bounded sections; no diff segments are included. "
                    f"Aim for {turns} turns including output. Group related questions by path and read each dependency once. "
                    "Use the section reviews for local checks. Investigate the open questions below and any "
                    "relationship between sections that the sections may have missed. "
                    f"{bundle.store.relative(bundle.store.index())} lists reviewable text patches and their sections. Read it and use the patches under "
                    f"{bundle.store.relative(bundle.store.directory)}/patches/ to trace relationships. Read the ledger {bundle.store.relative(bundle.store.ledger('bundle'))} "
                    f"({meta['entries']} entries, {meta['bytes']} bytes, sha256 {meta['sha256']}) and the head checkout. "
                    "Report only defects you can establish. Findings recorded by earlier sections stay recorded and cannot "
                    f"be withdrawn here; do not repeat them. Return at most {e.MAX_FINDINGS} findings.\n")
        current = e.token_bound(e.consolidation_text(
            bundle, "claude", "bundle", bundle.store, meta, "", len(bundle["sections"]), turns))
        previous_bound = e.token_bound(e.prompt_text(bundle, "claude", "bundle", previous))
        self.assertLessEqual(current, previous_bound)
        block = e.token_bound(e.question_block(ledger.questions(), 1))
        reserved = bundle["learnings"]["bytes"] + e.token_bound(json.dumps(e.OUTPUT_SCHEMA))
        available = previous_bound + reserved + block
        settings = dict(SMALL, suggested_turns=turns, max_model_tokens=available + SMALL["max_output_tokens"])
        public, shown, omitted = e.final_prompt(bundle, "claude", "bundle", ledger, settings)
        self.assertIn(e.stage_target(settings, len(bundle["sections"])), public)
        self.assertEqual((1, 0), (shown, omitted))
        self.assertIn(question["question"], public)
        self.assertLessEqual(e.token_bound(public) + reserved, available)

    def test_pacing_cannot_displace_an_admitted_question(self):
        bundle = self.bundle()
        args = (bundle, "claude", "bundle", bundle.store, e.Ledger().meta(), "", 2, 80)
        unpaced = e.token_bound(e.consolidation_text(*args))
        for width in (e.sections.DIGITS, e.sections.DIGITS + 1, 400):
            with self.subTest(width=width):
                maximum = 10 ** width - 1
                settings = dict(SMALL, ai_timeout=maximum, max_output_tokens=maximum)
                paced = e.consolidation_text(*args, policy=settings)
                self.assertLessEqual(e.token_bound(paced), unpaced)
                self.assertIn("Read it and ledger", paced)

    def test_empty_ledger_still_checks_plausible_cross_section_interactions(self):
        bundle = self.bundle()
        for provider, policy in (("claude", SMALL), ("codex", None)):
            with self.subTest(provider=provider):
                prompt = e.consolidation_text(bundle, provider, "callers", bundle.store,
                                              e.Ledger().meta(), "", 2, 80, policy)
                self.assertIn("Check plausible cross-section interactions from the index", prompt)
                self.assertNotIn("if none remain, return empty findings", prompt)
                self.assertNotIn(e.READ_ALL_CHANGED, prompt)

    def test_the_ledger_and_index_are_read_not_merely_present(self):
        bundle = self.bundle()
        count = len(bundle["sections"])
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        facts = {}
        question = {"path": "reader.py", "question": "Does the reader tolerate a writer that drops state?"}
        producer = finding(path="writer.py", title="Writer drops the state it was given")

        def invoke(current, prompt, schema, validator, key):
            number = len(facts)
            facts[number] = prompt
            if key == "findings":                       # the cross-section stage
                ledger = (bundle.store.ledger("bundle")).read_text()
                self.assertIn(producer["title"], ledger)
                self.assertIn(question["question"], prompt)
                return {"findings": [finding(path="reader.py", title="Reader assumes state that the writer drops")],
                        "receipt": section_receipt("bundle")}
            # A section reads the ledger and index files the prompt names, as the file tools would.
            ledger_path = re.search(r"([\w./-]*ledger/bundle\.txt)", prompt).group(1)
            index_path = re.search(r"([\w./-]*index\.tsv)", prompt).group(1)
            self.assertTrue((self.root / ledger_path).is_file() and (self.root / index_path).is_file())
            earlier = (self.root / ledger_path).read_text()
            if number == 0:
                self.assertEqual("", earlier)
                return {"output": {"findings": [producer], "questions": [question]}, "receipt": section_receipt("bundle")}
            self.assertIn(producer["title"], earlier)
            self.assertIn(question["question"], earlier)
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle")}

        records = e.run_pass(policy, bundle, "bundle", self.root, invoke)
        self.assertEqual(count + 1, len(facts))
        self.assertEqual(1, records[-1]["questions_shown"] + records[-1]["questions_omitted"])
        self.assertEqual(0, records[-1]["questions_omitted"])
        self.assertEqual(2, records[1]["ledger"]["entries"])
        expected = e.Ledger()
        expected.add(0, records[0]["output"])
        self.assertEqual(expected.meta(), records[1]["ledger"])

    def test_questions_that_do_not_fit_the_final_stage_are_counted_not_dropped(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=1000, max_budget_usd=500.0)
        many = [{"path": "reader.py", "question": f"Question {i}. " + "detail " * 400} for i in range(e.MAX_FINDINGS)]
        calls = []
        records = e.run_pass(policy, bundle, "bundle", self.root, self.invoke_factory(
            {i: {"findings": [], "questions": many} for i in range(len(bundle["sections"]))}, calls))
        final = records[-1]
        total = len(bundle["sections"]) * len(many)
        self.assertEqual(total, final["questions_shown"] + final["questions_omitted"])
        self.assertGreater(final["questions_omitted"], 0)
        available = policy["max_model_tokens"] - policy["max_output_tokens"]
        self.assertLessEqual(e.token_bound(calls[-1]["prompt"]) + e.token_bound(json.dumps(e.OUTPUT_SCHEMA)), available)
        self.assertIn(f"{final['questions_shown']} of {total} shown", calls[-1]["prompt"])
        e.validate_result(e.combine_results(policy, [("bundle", records)]), dict(policy, passes=["bundle"]), bundle, prompts=True)

    def test_consolidation_omits_read_all_while_sections_and_single_pass_keep_full_coverage(self):
        # Synthetic large multi-file repo mirroring #2599's multi-section / two-question shape.
        for i in range(36):
            (self.root / f"mod_{i:02d}.py").write_text(f"def fn_{i}(x):\n    return x + {i}\n" + "# pad\n" * 40)
        self.git("add", ".")
        self.git("commit", "-qm", "many-files")
        self.head = self.git("rev-parse", "HEAD")
        bundle = self.bundle()
        count = len(bundle["sections"])
        self.assertGreaterEqual(count, 2)
        self.assertGreaterEqual(len(bundle["files"]), 38)
        # Single-section prompts retain the full-scope read directive for both providers.
        single = e.Bundle(bundle, sections=[bundle["sections"][0]])
        single.store = bundle.store
        for single_prompt in (e.claude_prompt(single, "bundle"), e.claude_prompt(single, "callers"),
                              e.codex_prompt(single)):
            self.assertIn(e.READ_ALL_CHANGED, single_prompt)
        # Multi-section runs preserve READ_ALL_CHANGED on every section and drop it only on consolidation.
        questions = [{"path": "reader.py", "question": "Does reader handle None from writer?"},
                     {"path": "mod_00.py", "question": "Does mod_00 depend on writer state?"}]
        for provider, strategy in (("claude", "bundle"), ("claude", "callers"), ("codex", "callers")):
            policy = dict(SMALL, provider=provider, passes=[strategy], max_turns=80, max_budget_usd=50.0)
            calls = []

            def invoke(current, prompt, schema, validator, key, strategy=strategy, provider=provider):
                calls.append({"prompt": prompt, "key": key})
                stage = len(calls) - 1
                raw = ({"findings": [finding(path="writer.py")], "questions": questions} if stage == 0
                       else {"findings": [], "questions": []} if key == "output"
                       else {"findings": [finding(path="reader.py", title="Cross-section state loss")]})
                validated = validator(raw)
                r = section_receipt(strategy)
                r["provider"] = provider
                return {key: validated, "receipt": r}

            records = e.run_pass(policy, bundle, strategy, self.root, invoke)
            self.assertEqual(count + 1, len(calls))
            for idx in range(count):
                self.assertIn(e.READ_ALL_CHANGED, calls[idx]["prompt"])
            final_prompt = calls[-1]["prompt"]
            self.assertNotIn(e.READ_ALL_CHANGED, final_prompt)
            self.assertIn("Sections already reviewed every text patch. Do not re-read", final_prompt)
            for q in questions:
                self.assertIn(q["question"], final_prompt)
            self.assertIn("index.tsv lists reviewable text patches", final_prompt)
            self.assertIn("Read it and ledger", final_prompt)
            combined = e.combine_results(policy, [(strategy, records)])
            e.validate_result(combined, policy, bundle, prompts=True)
            jobs.validate_locations(combined, self.root, self.head)
            for finding_item in combined["findings"]:
                self.assertNotIn(e.UNVERIFIED_LOCATION_NOTE, finding_item["consequence"])

    def test_multisection_consolidation_normalizes_dot_slash_and_fails_closed_on_invalid_locations(self):
        # Synthetic multi-section pass mirroring #2600 (sections succeed, consolidation emits findings).
        (self.root / " spaced.py").write_text("# note\n" * 20)
        self.git("add", ".")
        self.git("commit", "-qm", "add spaced path")
        self.head = self.git("rev-parse", "HEAD")
        bundle = self.bundle()
        count = len(bundle["sections"])
        self.assertGreaterEqual(count, 2)
        policy = dict(SMALL, provider="codex", passes=["callers"], max_turns=80, max_budget_usd=50.0)

        def run_with_consolidation(consolidation_findings):
            stage_idx = {"n": 0}

            def invoke(current, prompt, schema, validator, key):
                n = stage_idx["n"]
                stage_idx["n"] += 1
                if key == "output":
                    raw = ({"findings": [finding(path="./writer.py")],
                            "questions": [{"path": " ./reader.py ", "question": "Check reader?"}]}
                           if n == 0 else {"findings": [], "questions": []})
                else:
                    raw = {"findings": consolidation_findings}
                validated = validator(raw)
                r = section_receipt("callers")
                r["provider"] = "codex"
                return {key: validated, "receipt": r}

            return e.run_pass(policy, bundle, "callers", self.root, invoke)

        # Harmless ./ prefix normalizes end-to-end and passes strict artifact and location validation.
        records = run_with_consolidation([
            finding(path=" ./reader.py ", title="Normalized consolidation finding"),
            finding(path="./ spaced.py", title="Finding at a leading-space filename"),
        ])
        self.assertEqual("writer.py", records[0]["output"]["findings"][0]["path"])
        self.assertEqual("reader.py", records[0]["output"]["questions"][0]["path"])
        self.assertEqual("reader.py", records[-1]["output"]["findings"][0]["path"])
        combined = e.combine_results(policy, [("callers", records)])
        e.validate_result(combined, policy, bundle, prompts=True)
        jobs.validate_locations(combined, self.root, self.head)
        self.assertEqual([" spaced.py", "reader.py", "writer.py"], [f["path"] for f in combined["findings"]])
        for finding_item in combined["findings"]:
            self.assertNotIn(e.UNVERIFIED_LOCATION_NOTE, finding_item["consequence"])

        # Genuinely invalid consolidation findings still fail closed with exact non-secret causes.
        invalid_cases = (
            (finding(path="../outside.py"), r"\(unsafe path\)"),
            (finding(path="./.git/config"), r"\(unsafe path\)"),
            (finding(line=0), r"\(non-positive line\)"),
            (finding(line=9, end_line=4), r"\(end_line < line\)"),
            (finding(confidence="certain"), r"\(invalid confidence\)"),
        )
        for bad_finding, suffix in invalid_cases:
            with self.subTest(bad_finding=bad_finding, suffix=suffix):
                with self.assertRaises(e.IncompleteReviewAbort) as caught:
                    run_with_consolidation([bad_finding])
                self.assertRegex(str(caught.exception), r"Invalid finding location or confidence " + suffix)
                diagnostic = e.reliability.diagnostic(caught.exception)
                self.assertEqual("sections_incomplete", diagnostic["reason"])
                self.assertEqual({"strategy": "callers", "completed": count, "total": count + 1},
                                 diagnostic["progress"])

    def test_a_stop_in_the_middle_leaves_the_pass_incomplete_with_counters_only(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        for failure in ("Provider timed out at config.ai_timeout; no paid retry", "Claude stopped at a blocking limit",
                        "Invalid or truncated JSON; output must be one complete unfenced JSON object"):
            calls = []

            def invoke(current, prompt, schema, validator, key, failure=failure):
                calls.append(1)
                if len(calls) == 2:
                    raise e.ReviewAbort(failure)
                return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle")}

            with self.subTest(failure=failure), self.assertRaises(e.IncompleteReviewAbort) as stopped:
                e.run_pass(policy, bundle, "bundle", self.root, invoke)
            self.assertEqual(2, len(calls), "no section ran after the failed one")
            self.assertEqual({"strategy": "bundle", "completed": 1, "total": len(bundle["sections"]) + 1},
                             stopped.exception.progress)
            self.assertIn(failure, str(stopped.exception))
            self.assertEqual("sections_incomplete", __import__("scripts.review_reliability", fromlist=["x"]).reason(stopped.exception))

    def test_only_budget_exhaustion_between_sections_is_incomplete(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=2, max_budget_usd=0.5, ai_timeout=300)
        calls = []

        def invoke(current, prompt, schema, validator, key):
            calls.append(1)
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle", turns=1, cost=0.5)}

        with self.assertRaises(e.IncompleteReviewAbort) as stopped:
            e.run_pass(policy, bundle, "bundle", self.root, invoke)
        self.assertEqual(1, len(calls))
        self.assertEqual("budget_limit", e.reliability.reason(stopped.exception))
        self.assertEqual(1, stopped.exception.progress["completed"])

    def test_turns_and_time_used_by_earlier_sections_never_stop_later_launches(self):
        bundle = self.bundle()
        count = len(bundle["sections"])
        clock = Clock()
        policy = dict(SMALL, max_turns=2, max_budget_usd=50.0, ai_timeout=300)
        seen = []

        def invoke(current, prompt, schema, validator, key):
            seen.append((current["max_turns"], current["ai_timeout"]))
            clock.now += 200                   # longer than ai_timeout in total
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle", turns=2, cost=0.1)}

        records = e.run_pass(policy, bundle, "bundle", self.root, invoke, clock=clock)
        self.assertEqual([(2, 300)] * (count + 1), seen)
        self.assertEqual("consolidation", records[-1]["kind"])

    def test_late_consolidation_never_earns_coverage(self):
        bundle = self.bundle()
        clock = Clock()
        policy = dict(SMALL, max_budget_usd=50.0)

        def invoke(current, prompt, schema, validator, key):
            if key == "findings":
                clock.now += current["ai_timeout"] + 1
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle")}

        with self.assertRaises(e.IncompleteReviewAbort) as stopped:
            e.run_pass(policy, bundle, "bundle", self.root, invoke, clock=clock)
        self.assertEqual("provider_timeout", e.reliability.reason(stopped.exception))
        self.assertEqual(len(bundle["sections"]), stopped.exception.progress["completed"])

    def test_uncapped_multi_section_pass_finishes_all_sections_while_tracking_cost_and_turns(self):
        bundle = self.bundle()
        count = len(bundle["sections"])
        policy = dict(SMALL, max_turns=2, max_budget_usd=None, ai_timeout=300)
        seen = []

        def invoke(current, prompt, schema, validator, key):
            seen.append(current.get("max_budget_usd"))
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle", turns=2, cost=10.0)}

        records = e.run_pass(policy, bundle, "bundle", self.root, invoke)
        self.assertEqual([None] * (count + 1), seen)
        self.assertEqual("consolidation", records[-1]["kind"])
        summary = e.pass_receipt(policy, "bundle", records)
        self.assertAlmostEqual(10.0 * (count + 1), summary["cost_usd"])
        # Turn limit still stops an uncapped pass.
        def over_turns(current, prompt, schema, validator, key):
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle", turns=3, cost=1.0)}
        with self.assertRaises(e.IncompleteReviewAbort) as stopped:
            e.run_pass(policy, bundle, "bundle", self.root, over_turns)
        self.assertEqual("turn_limit", e.reliability.reason(stopped.exception))

    def test_uncapped_pass_rejects_an_unrepresentable_total_cost(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_budget_usd=None)

        def invoke(current, prompt, schema, validator, key):
            return {"output": {"findings": [], "questions": []},
                    "receipt": section_receipt("bundle", cost=1e308)}

        records = e.run_pass(policy, bundle, "bundle", self.root, invoke)
        with self.assertRaisesRegex(e.ReviewAbort, "no valid total cost receipt"):
            e.pass_receipt(policy, "bundle", records)

    def test_budget_exhausted_by_sections_never_launches_consolidation(self):
        bundle = self.bundle()
        count = len(bundle["sections"])
        policy = dict(SMALL, max_turns=100, max_budget_usd=0.5 * count, ai_timeout=300)
        calls = []

        def invoke(current, prompt, schema, validator, key):
            calls.append(key)
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle", turns=1, cost=0.5)}

        with self.assertRaises(e.IncompleteReviewAbort) as stopped:
            e.run_pass(policy, bundle, "bundle", self.root, invoke)
        self.assertEqual(["output"] * count, calls)         # no consolidation launch
        self.assertEqual("budget_limit", e.reliability.reason(stopped.exception))
        self.assertEqual(count, stopped.exception.progress["completed"])
        self.assertEqual(count + 1, stopped.exception.progress["total"])

    def test_a_receipt_over_max_turns_is_an_incomplete_turn_abort(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=5, max_budget_usd=50.0)
        calls = []

        def invoke(current, prompt, schema, validator, key):
            calls.append(key)
            return {"output": {"findings": [], "questions": []}, "receipt": section_receipt("bundle", turns=6, cost=0.1)}

        with self.assertRaises(e.IncompleteReviewAbort) as stopped:
            e.run_pass(policy, bundle, "bundle", self.root, invoke)
        self.assertEqual("turn_limit", e.reliability.reason(stopped.exception))
        self.assertEqual(1, len(calls))
        self.assertEqual(0, stopped.exception.progress["completed"])

    def test_consolidation_launches_with_full_turns_after_heavy_sections(self):
        bundle = self.bundle()
        count = len(bundle["sections"])
        policy = dict(SMALL, max_turns=80, max_budget_usd=50.0)
        used = [13, 31] + [1] * (count - 2) + [50]
        calls = []

        def invoke(current, prompt, schema, validator, key):
            number = len(calls)
            calls.append(current["max_turns"])
            r = section_receipt("bundle", turns=used[number], cost=0.1)
            return {"output": {"findings": [], "questions": []}, "receipt": r}

        records = e.run_pass(policy, bundle, "bundle", self.root, invoke)
        self.assertEqual([80] * (count + 1), calls)
        self.assertEqual("consolidation", records[-1]["kind"])

        policy = dict(policy, passes=["bundle"])
        result = e.combine_results(policy, [("bundle", records)])
        self.assertGreater(result["receipt"]["passes"][0]["turns"], 80)
        e.validate_result(result, policy, bundle, prompts=True)
        records[-1]["receipt"]["turns"] = 81
        with self.assertRaises(e.TurnLimitAbort):
            e.validate_result(e.combine_results(policy, [("bundle", records)]), policy, bundle, prompts=True)

    def test_a_single_section_change_keeps_the_small_review_call_exactly(self):
        (self.root / "writer.py").write_text("def write(state):\n    return None\n")
        (self.root / "reader.py").write_text("def read(state):\n    return state\n")
        self.git("add", ".")
        self.git("commit", "-qm", "small")
        self.head = self.git("rev-parse", "HEAD")
        bundle = self.bundle(POLICY)
        self.assertEqual(1, len(bundle["sections"]))
        calls = []
        records = e.run_pass(POLICY, bundle, "bundle", self.root, self.invoke_factory(record=calls))
        self.assertEqual(1, len(calls))
        self.assertEqual("findings", calls[0]["key"])
        self.assertIs(e.OUTPUT_SCHEMA, calls[0]["schema"])
        self.assertEqual({k: POLICY[k] for k in ("max_turns", "max_budget_usd", "ai_timeout")},
                         {k: calls[0]["settings"][k] for k in ("max_turns", "max_budget_usd", "ai_timeout")})
        self.assertEqual(e.claude_prompt(bundle, "bundle"), calls[0]["prompt"])
        self.assertIsNone(records[0]["ledger"])


class ValidationTests(Repo):
    def passes(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0, passes=["bundle"])
        calls = []

        def invoke(current, prompt, schema, validator, key):
            calls.append(1)
            findings = [finding(path="writer.py", title=f"Candidate {len(calls)}")] if len(calls) < 3 else []
            if key == "output":
                return {"output": {"findings": findings, "questions": []}, "receipt": section_receipt("bundle")}
            return {"findings": findings, "receipt": section_receipt("bundle")}

        records = e.run_pass(policy, bundle, "bundle", self.root, invoke)
        return bundle, policy, e.combine_results(policy, [("bundle", records)])

    def fix(self, result, policy, mutate):
        data = copy.deepcopy(result)
        mutate(data)
        data["receipt"]["passes"] = [e.pass_receipt(policy, "bundle", data["invocations"]["bundle"])]
        data["findings"] = e.merge_findings(r["output"]["findings"] for r in data["invocations"]["bundle"])
        return data

    def test_the_publisher_recomputes_every_prompt_from_immutable_inputs(self):
        bundle, policy, result = self.passes()
        e.validate_result(result, policy, bundle, prompts=True)
        mutations = {
            "section hash": lambda d: d["invocations"]["bundle"][0].update(section_sha256="0" * 64),
            "manifest root": lambda d: d["invocations"]["bundle"][1].update(manifest_root="0" * 64),
            "prompt digest": lambda d: d["invocations"]["bundle"][0].update(prompt_sha256="0" * 64),
            "prompt size": lambda d: d["invocations"]["bundle"][0].update(prompt_bytes=1),
            "ledger digest": lambda d: d["invocations"]["bundle"][2]["ledger"].update(sha256="0" * 64),
            "ledger count": lambda d: d["invocations"]["bundle"][2]["ledger"].update(entries=99),
            "learning bytes": lambda d: d["invocations"]["bundle"][0].update(learnings_bytes=7),
            "duplicate section": lambda d: d["invocations"]["bundle"].insert(1, copy.deepcopy(d["invocations"]["bundle"][0])),
            "missing section": lambda d: d["invocations"]["bundle"].pop(1),
            "missing consolidation": lambda d: d["invocations"]["bundle"].pop(),
            "reordered": lambda d: d["invocations"]["bundle"].insert(0, d["invocations"]["bundle"].pop(1)),
            "foreign schema": lambda d: d["invocations"]["bundle"][0].update(schema="output"),
            "forged question count": lambda d: d["invocations"]["bundle"][-1].update(questions_omitted=5),
            "earlier output altered after the fact": lambda d: d["invocations"]["bundle"][0]["output"].update(
                findings=[finding(path="writer.py", title="Rewritten later")]),
        }
        for name, mutate in mutations.items():
            data = self.fix(result, policy, mutate)
            with self.subTest(name), self.assertRaises(e.ReviewAbort):
                e.validate_result(data, policy, bundle, prompts=True)

    def test_model_authored_coverage_claims_and_stale_plans_never_validate(self):
        bundle, policy, result = self.passes()
        data = copy.deepcopy(result)
        data["receipt"]["passes"][0]["covered"] = True
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(data, policy, bundle, prompts=True)
        data = copy.deepcopy(result)
        data["invocations"]["bundle"][0]["covered_files"] = ["writer.py"]
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(data, policy, bundle, prompts=True)
        stale = copy.deepcopy(bundle)
        stale["root"] = "9" * 64
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(result, policy, stale, prompts=True)
        smaller = e.build_bundle(self.root, self.head, self.base, dict(SMALL, max_model_tokens=60_000))
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(result, policy, smaller, prompts=True)

    def test_cumulative_cost_must_stay_inside_the_pass_allowance(self):
        bundle, policy, result = self.passes()
        spent = sum(r["receipt"]["cost_usd"] for r in result["invocations"]["bundle"])
        tight = dict(policy, max_budget_usd=spent - 0.01)
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(result, tight, bundle, prompts=True)

    def test_a_pass_receipt_must_equal_the_sum_of_its_invocations(self):
        bundle, policy, result = self.passes()
        for name, mutate in (("turns", lambda r: r.update(turns=r["turns"] - 1)),
                             ("files", lambda r: r.update(files_opened=[])),
                             ("usage", lambda r: r["usage"].update(input_tokens=r["usage"]["input_tokens"] + 1)),
                             ("cost", lambda r: r.update(cost_usd=r["cost_usd"] / 2)),
                             ("summaries", lambda r: r["invocations"][0].update(turns=r["invocations"][0]["turns"] + 1))):
            data = copy.deepcopy(result)
            mutate(data["receipt"]["passes"][0])
            with self.subTest(name), self.assertRaisesRegex(e.ReviewAbort, "does not match its invocations"):
                e.validate_result(data, policy, bundle)

    def test_more_than_twelve_aggregate_candidates_stay_visible(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0, passes=["bundle"])
        count = len(bundle["sections"]) + 1

        def invoke(current, prompt, schema, validator, key):
            number = len(seen)
            seen.append(1)
            items = [finding(path="writer.py", line=number * 10 + i + 1, end_line=number * 10 + i + 1,
                             title=f"Candidate {number}.{i}") for i in range(e.MAX_FINDINGS)]
            if key == "output":
                return {"output": {"findings": items, "questions": []}, "receipt": section_receipt("bundle")}
            return {"findings": items, "receipt": section_receipt("bundle")}

        seen = []
        records = e.run_pass(policy, bundle, "bundle", self.root, invoke)
        result = e.combine_results(policy, [("bundle", records)])
        self.assertEqual(count * e.MAX_FINDINGS, len(result["findings"]))
        self.assertGreater(len(result["findings"]), 12)
        e.validate_result(result, policy, bundle, prompts=True)
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(dict(result, findings=result["findings"][:-1]), policy, bundle, prompts=True)


class CredentialTests(Repo):
    def test_one_credential_choice_spans_every_section_and_the_fallback_happens_once(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        keys, calls = [], []
        billing = [{"type": "system", "subtype": "init"},
                   {"type": "assistant", "error": "billing_error", "is_api_error_message": True, "api_error_status": 400,
                    "message": {"content": [{"type": "text", "text": "x"}],
                                "usage": {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0,
                                          "cache_read_input_tokens": 0}}},
                   {"type": "result", "subtype": "success", "is_error": True, "terminal_reason": "api_error",
                    "api_error_status": 400, "num_turns": 1, "modelUsage": {}, "total_cost_usd": 0,
                    "usage": {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0,
                              "cache_read_input_tokens": 0}}]
        good = [{"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "total_cost_usd": 0.1,
                 "usage": {"input_tokens": 10, "output_tokens": 5}, "modelUsage": {"claude-sonnet-5-5": {}},
                 "structured_output": {"findings": [], "questions": []}}]

        def run(command, **kwargs):
            key = kwargs["env"].get("ANTHROPIC_API_KEY")
            keys.append(key)
            calls.append(command)
            schema = json.loads(command[command.index("--json-schema") + 1])
            structured = {"findings": [], "questions": []} if "questions" in schema["properties"] else {"findings": []}
            transcript = billing if key == "primary" and len(keys) == 1 else [dict(good[0], structured_output=structured)]
            out = "\n".join(json.dumps(event) for event in transcript)
            return subprocess.CompletedProcess(command, 1 if transcript is billing else 0, out, "")

        credentials = None
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "primary", "ANTHROPIC_API_KEY_2": "secondary"}), \
                patch.object(e.subprocess, "run", side_effect=run):
            credentials = e.ClaudeCredentials()

            def invoke(current, prompt, schema, validator, key):
                return e.run_claude(current, bundle, "bundle", self.root, prompt=prompt, schema=schema,
                                    validate_output=validator, output_key=key, credentials=credentials)

            records = e.run_pass(policy, bundle, "bundle", self.root, invoke)
        count = len(bundle["sections"]) + 1
        self.assertEqual(count + 1, len(calls), "one zero-work refusal, then exactly one launch per invocation")
        self.assertEqual(["primary"] + ["secondary"] * count, keys)
        self.assertEqual(count, len(records))
        self.assertTrue(credentials.started and credentials.using_secondary)

    def test_a_billing_refusal_in_a_later_section_never_switches_accounts(self):
        bundle = self.bundle()
        policy = dict(SMALL, max_turns=100, max_budget_usd=50.0)
        keys = []
        zero = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        billing = [{"type": "system", "subtype": "init"},
                   {"type": "assistant", "error": "billing_error", "is_api_error_message": True, "api_error_status": 400,
                    "message": {"content": [{"type": "text", "text": "x"}], "usage": zero}},
                   {"type": "result", "subtype": "success", "is_error": True, "terminal_reason": "api_error",
                    "api_error_status": 400, "num_turns": 1, "modelUsage": {}, "total_cost_usd": 0, "usage": zero}]
        good = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "total_cost_usd": 0.1,
                "usage": {"input_tokens": 10, "output_tokens": 5}, "modelUsage": {"claude-sonnet-5-5": {}},
                "structured_output": {"findings": [], "questions": []}}

        def run(command, **kwargs):
            keys.append(kwargs["env"].get("ANTHROPIC_API_KEY"))
            transcript = [good] if len(keys) == 1 else billing
            return subprocess.CompletedProcess(command, 0 if len(keys) == 1 else 1,
                                               "\n".join(json.dumps(event) for event in transcript), "")

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "primary", "ANTHROPIC_API_KEY_2": "secondary"}), \
                patch.object(e.subprocess, "run", side_effect=run):
            credentials = e.ClaudeCredentials()

            def invoke(current, prompt, schema, validator, key):
                return e.run_claude(current, bundle, "bundle", self.root, prompt=prompt, schema=schema,
                                    validate_output=validator, output_key=key, credentials=credentials)

            with self.assertRaises(e.IncompleteReviewAbort) as stopped:
                e.run_pass(policy, bundle, "bundle", self.root, invoke)
        self.assertEqual(["primary", "primary"], keys, "the secondary key is never tried after a completed invocation")
        self.assertEqual(1, stopped.exception.progress["completed"])
        self.assertFalse(credentials.using_secondary)


class FakeProcess:
    """The launcher process: a real pipe so the monitor's selector behaves, scripted exit status."""

    created = []

    def __init__(self, code=0, runs=0, emit=b""):
        read, self.write = os.pipe()
        self.stdout = os.fdopen(read, "rb", buffering=0)
        FakeProcess.created.append(self)
        self.code, self.runs, self.killed = code, runs, False
        if emit:
            os.write(self.write, emit)

    def poll(self):
        if self.killed:
            return self.code
        if self.runs > 0:
            self.runs -= 1
            return None
        return self.code

    def wait(self, timeout=None):
        self.release()
        return self.code

    def kill(self):
        self.killed, self.code = True, -9
        self.release()

    def release(self):
        if self.write is not None:
            os.close(self.write)
            self.write = None


class FakeSessions:
    def __init__(self, process, texts, output):
        self.process, self.texts, self.output = process, texts, output
        self.entered = self.closed = 0
        self.kwargs = self.started = None

    def session(self, workspace, **kwargs):
        owner = self
        import contextlib

        @contextlib.contextmanager
        def manager():
            owner.entered, owner.kwargs = owner.entered + 1, kwargs
            try:
                yield owner
            finally:
                owner.closed += 1
        return manager()

    home = Path("/session/home")

    def start(self, prompt, *, head, model, effort):
        self.started = (prompt, str(head), model, effort)
        return self.process

    def rollout_texts(self):
        return self.texts

    def read_output(self):
        return self.output


CODEX = dict(POLICY, model="gpt-6.1-terra", provider="codex", passes=["callers"], max_model_tokens=90000)


def rollout(turns=1, error=None):
    events = [{"type": "turn_context", "payload": {"model": "gpt-6.1-terra"}}]
    for turn in range(1, turns + 1):
        events += [{"type": "response_item", "payload": {"type": "function_call", "name": "exec_command", "call_id": f"r{turn}",
                    "arguments": json.dumps({"cmd": "cat -- src/app.py", "workdir": "/head"})}},
                   {"type": "response_item", "payload": {"type": "function_call_output", "call_id": f"r{turn}",
                    "output": "Process exited with code 0\nOutput:\nsource"}},
                   {"type": "event_msg", "payload": {"type": "token_count", "info": {
                       "last_token_usage": {"input_tokens": 100, "output_tokens": 20},
                       "total_token_usage": {"input_tokens": 100 * turn, "output_tokens": 20 * turn,
                                             "total_tokens": 120 * turn}}}}]
    if error:
        events.append({"type": "event_msg", "payload": {"type": "task_complete", "error": error}})
    return "\n".join(json.dumps(v) for v in events)


class IsolatedRunTests(unittest.TestCase):
    """The engine's seam for sessions that run under another account (no sudo here, only the interface)."""

    def tearDown(self):
        for process in FakeProcess.created:
            process.release()
            process.stdout.close()
        FakeProcess.created.clear()

    def run_session(self, sessions, **overrides):
        settings = dict(CODEX, **overrides.pop("settings", {}))
        with tempfile.TemporaryDirectory() as tmp, patch.object(e, "configure_codex") as configured:
            result = e.run_codex(settings, EMPTY_BUNDLE, "callers", Path("/head"), "/action", Path(tmp) / "home", Path(tmp),
                                 prompt="review this", sessions=sessions, **overrides)
            self.configured = configured
        return result

    def test_a_session_yields_a_receipt_from_its_own_rollout_and_always_closes(self):
        sessions = FakeSessions(FakeProcess(), [("sessions/r.jsonl", rollout())], '{"findings": []}')
        result = self.run_session(sessions)
        self.assertEqual([], result["findings"])
        self.assertEqual(("codex", 1, ["src/app.py"]), (result["receipt"]["provider"], result["receipt"]["turns"],
                                                       result["receipt"]["files_opened"]))
        self.assertGreater(result["receipt"]["cost_usd"], 0)
        self.assertEqual(("review this", "/head", "gpt-6.1-terra", "medium"), sessions.started)
        self.assertEqual((1, 1), (sessions.entered, sessions.closed))
        self.assertEqual(json.dumps(e.OUTPUT_SCHEMA, sort_keys=True), sessions.kwargs["schema_text"])
        self.assertGreater(sessions.kwargs["max_bytes"], 0)
        with patch.object(e, "configure_codex") as configure:
            sessions.kwargs["configure"](Path("/staged"))
        configure.assert_called_once_with(Path("/staged"), dict(CODEX))

    def test_a_descendant_holding_the_pipe_open_does_not_delay_a_finished_session(self):
        process = FakeProcess()
        sessions = FakeSessions(process, [("sessions/r.jsonl", rollout())], '{"findings": []}')
        self.addCleanup(process.release)
        started = time.monotonic()
        self.run_session(sessions, settings={"ai_timeout": 5})
        self.assertLess(time.monotonic() - started, 4, "waited for pipe EOF that a descendant still holds")

    def test_failures_name_only_fixed_causes_and_still_close_the_session(self):
        recorded = {"message": "private", "codex_error_info": {"response_stream_disconnected": {"http_status_code": None}}}
        cases = (("recorded error", FakeProcess(code=1), [("sessions/r.jsonl", rollout(error=recorded))], '{"findings": []}',
                  r"^OpenAI response stream disconnected; request the review again"),
                 ("launcher text", FakeProcess(code=1, emit=b"Error: Could not restrict access to /private/path"),
                  [], None, "codex_action_error=privilege_removal"),
                 ("unknown", FakeProcess(code=1), [], None, "^Codex session failed; inspect provider account"),
                 ("no output", FakeProcess(), [("sessions/r.jsonl", rollout())], None, "output file is missing"),
                 ("bad json", FakeProcess(), [("sessions/r.jsonl", rollout())], "{not json", "Invalid or truncated JSON"),
                 ("two rollouts", FakeProcess(), [("a.jsonl", rollout()), ("b.jsonl", "")], '{"findings": []}',
                  "does not attest one fresh pass"))
        for name, process, texts, output, message in cases:
            sessions = FakeSessions(process, texts, output)
            with self.subTest(name), self.assertRaisesRegex(e.ReviewAbort, message) as caught:
                self.run_session(sessions)
            self.assertEqual(1, sessions.closed)
            self.assertNotIn("private", str(caught.exception))

    def test_a_session_that_never_ends_is_killed_at_the_deadline_and_a_turn_overrun_stops_it(self):
        process = FakeProcess(runs=10 ** 9)
        sessions = FakeSessions(process, [("sessions/r.jsonl", rollout())], None)
        with self.assertRaisesRegex(e.ReviewAbort, "exceeded config.ai_timeout"):
            self.run_session(sessions, settings={"ai_timeout": 0.3})
        self.assertTrue(process.killed)
        self.assertEqual(1, sessions.closed)
        process = FakeProcess(runs=10 ** 9)
        sessions = FakeSessions(process, [("sessions/r.jsonl", rollout(turns=3))], None)
        with self.assertRaisesRegex(e.ReviewAbort, "max_turns"):
            self.run_session(sessions, settings={"max_turns": 2})
        self.assertTrue(process.killed)
        self.assertEqual(1, sessions.closed)

    def test_uncapped_codex_session_finishes_without_budget_stop_and_keeps_cost_receipt(self):
        process = FakeProcess(runs=1, emit=b"ready")
        sessions = FakeSessions(process, [("sessions/r.jsonl", rollout(turns=2))], '{"findings": []}')
        with patch.object(e, "codex_progress", wraps=e.codex_progress) as progress:
            result = self.run_session(sessions, settings={"max_budget_usd": None})
        self.assertEqual([False, True], [call.kwargs.get("strict", False) for call in progress.call_args_list])
        self.assertEqual(2, result["receipt"]["turns"])
        self.assertGreater(result["receipt"]["cost_usd"], 0)
        self.assertEqual(1, sessions.closed)

    def test_explicit_budget_stops_the_live_codex_session_before_final_receipt(self):
        process = FakeProcess(runs=2, emit=b"ready")
        sessions = FakeSessions(process, [("sessions/r.jsonl", rollout(turns=2))], None)
        with self.assertRaisesRegex(e.BudgetLimitAbort, "max_budget_usd"):
            self.run_session(sessions, settings={"max_budget_usd": 0.0000001})
        self.assertTrue(process.killed)
        self.assertEqual(1, sessions.closed)

    def test_an_oversized_prompt_stops_before_any_session_is_created(self):
        sessions = FakeSessions(FakeProcess(), [], None)
        settings = dict(CODEX, max_model_tokens=20000, max_output_tokens=16000)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(e.InputLimitAbort, "Codex prompt exceeds"):
            e.run_codex(settings, EMPTY_BUNDLE, "callers", Path("/head"), "/action", Path(tmp), Path(tmp),
                        prompt="x" * 5000, sessions=sessions)
        self.assertEqual(0, sessions.entered)


if __name__ == "__main__":
    unittest.main()
