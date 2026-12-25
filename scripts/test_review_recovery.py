# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline worker deaths, cumulative limits, and local readback."""
import os
import sqlite3
import tempfile
import unittest

from scripts import review_engine as engine, review_recovery as recovery
from scripts import test_review_sections as fixtures
from scripts.test_review_engine import finding


class Sink:
    def __init__(self):
        self.items = {}
        self.writes = 0

    def read(self, key):
        return self.items.get(key)

    def create_once(self, key, body):
        self.writes += 1
        if key in self.items:
            raise AssertionError("duplicate write")
        self.items[key] = body


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        repo = fixtures.RepositoryPlanTests()
        repo.setUp()
        self.addCleanup(repo.doCleanups)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = repo
        self.now = 100
        self.calls = []

    def start(self, depth="default", lines=1, **changes):
        repo = self.repo
        (repo.root / "keep.txt").write_text("a line of ordinary text\n" * lines)
        head = repo.head()
        self.policy = dict(engine.policy(depth), max_model_tokens=90000, **changes)
        self.bundle = engine.build_bundle(repo.root, head, repo.base, self.policy)
        self.ctx = dict(repository="example/demo", number=1, head=head, base=repo.base,
                        reviewer="a" * 40, run=42, attempt=1, command=12)
        self.job = recovery.Supervisor(self.temp.name, self.ctx, self.policy, self.bundle,
                                       clock=lambda: self.now)
        self.addCleanup(self.job.close)
        return self.job

    def live(self):
        return self.ctx.copy()

    def invoke(self, strategy, policy, prompt, schema, validator, key):
        self.calls.append((strategy, policy))
        receipt = dict(provider=policy["provider"], model=policy["model"], strategy=strategy,
                       status="complete", turns=1, files_opened=["keep.txt"], cost_usd=0.25,
                       usage=dict(input_tokens=100, output_tokens=20))
        return dict(receipt=receipt, output=dict(findings=[finding(path="keep.txt")], questions=[]))

    def crash(self):
        raise InterruptedError

    def pause(self):
        with self.assertRaises(InterruptedError):
            self.job.run(self.live, self.invoke, after_commit=self.crash)

    def test_small_lost_publication_ack(self):
        job = self.start()
        result = job.run(self.live, self.invoke)
        self.assertEqual(2, len(result["receipt"]["passes"]))
        sink = Sink()
        create = sink.create_once
        def lost(key, body):
            create(key, body)
            raise TimeoutError
        sink.create_once = lost
        with self.assertRaises(TimeoutError):
            job.publish(self.live, sink)
        key = job.publish(self.live, sink)
        self.assertEqual(key, job.publish(self.live, sink))
        self.assertEqual((2, 1), (len(self.calls), sink.writes))
        sink.items[key] = b"corrupt"
        with self.assertRaises(engine.ReviewAbort):
            job.publish(self.live, sink)

    def test_sections_and_consolidation(self):
        job = self.start("codex", 5400)
        self.assertGreater(len(job.plan), 2)
        self.assertEqual("consolidation", job.plan[-1][1])
        for n in range(len(job.plan)):
            self.pause()
            self.assertEqual(n+1, job.coverage()["validated"])
            self.assertEqual(n+1, len(self.calls))
            self.assertIsNone(self.calls[-1][1]["max_budget_usd"])
            self.assertEqual(self.policy["max_turns"], self.calls[-1][1]["max_turns"])
            self.assertEqual(self.policy["ai_timeout"], self.calls[-1][1]["ai_timeout"])
            self.now += 1
        self.assertEqual(1, len(job.run(self.live, self.invoke)["receipt"]["passes"]))
        self.assertEqual(len(job.plan), len(self.calls))

    def test_sections_and_consolidation_with_explicit_budget(self):
        job = self.start("codex", 5400, max_budget_usd=5.0)
        self.assertGreater(len(job.plan), 2)
        self.assertEqual("consolidation", job.plan[-1][1])
        for n in range(len(job.plan)):
            self.pause()
            self.assertEqual(n+1, job.coverage()["validated"])
            self.assertEqual(n+1, len(self.calls))
            self.assertEqual(self.policy["max_budget_usd"] - n*0.25, self.calls[-1][1]["max_budget_usd"])
            self.assertEqual(self.policy["max_turns"], self.calls[-1][1]["max_turns"])
            self.assertEqual(self.policy["ai_timeout"], self.calls[-1][1]["ai_timeout"])
            self.now += 1
        self.assertEqual(1, len(job.run(self.live, self.invoke)["receipt"]["passes"]))
        self.assertEqual(len(job.plan), len(self.calls))

    def test_result_rechecks_live_state_before_returning(self):
        job = self.start()
        job.run(self.live, self.invoke)
        seen = []

        def moving():
            seen.append(1)
            return self.live() if len(seen) == 1 else dict(self.ctx, head="f" * 40)
        with self.assertRaises(engine.ReviewAbort):
            job.result(moving)
        self.assertEqual(2, len(seen))

    def test_final_turn_stop(self):
        (self.repo.root / "reader.txt").write_text("reader entry\n" * 2500)
        job = self.start(lines=1800)
        self.assertEqual(6, len(job.plan))
        def stop_last(*args):
            if len(self.calls) == 5:
                raise engine.TurnLimitAbort("synthetic")
            return self.invoke(*args)

        with self.assertRaises(engine.IncompleteReviewAbort):
            job.run(self.live, stop_last)
        partial = job.incomplete(self.live)
        self.assertEqual("turn_limit", partial["stopped"])
        self.assertEqual([3, 2], [len(partial["invocations"][s]) for s in self.policy["passes"]])
        self.assertTrue(partial["findings"])
        self.assertNotIn("receipt", partial)
        engine.validate_stopped(partial, self.policy, self.bundle, prompts=True)
        sink = Sink()
        with self.assertRaises(engine.ReviewAbort):
            job.publish(self.live, sink)
        self.assertEqual(0, sink.writes)
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)
        self.assertEqual(5, len(self.calls))
        with self.assertRaises(engine.ReviewAbort):
            job.incomplete(lambda: dict(self.ctx, head="f" * 40))
        job.db.execute("DELETE FROM journal WHERE seq=2")
        with self.assertRaises(engine.ReviewAbort):
            job.incomplete(self.live)

    def test_unknown_outcome(self):
        job = self.start()
        with self.assertRaises(InterruptedError):
            job.run(self.live, lambda *args: self.crash())
        self.assertTrue(job.coverage()["uncertain"])
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)
        self.assertFalse(self.calls)

    def test_stale_or_incomplete(self):
        job = self.start()
        self.pause()
        with self.assertRaises(engine.ReviewAbort):
            job.publish(self.live, Sink())
        for name in self.ctx:
            with self.assertRaises(engine.ReviewAbort):
                job.run(lambda: dict(self.ctx, **{name: "wrong"}), self.invoke)
        self.policy["max_turns"] += 1
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)
        self.assertEqual(1, len(self.calls))

    def test_journal_integrity_and_exclusivity(self):
        job = self.start()
        self.pause()
        other = sqlite3.connect(job.path, timeout=0)
        self.addCleanup(other.close)
        with self.assertRaises(sqlite3.OperationalError):
            other.execute("DELETE FROM journal")
        with job.db:
            job.db.execute("DELETE FROM journal WHERE seq=3")
        with self.assertRaisesRegex(engine.ReviewAbort, "rolled back"):
            job.run(self.live, self.invoke)
        with job.db:
            job.db.execute("UPDATE journal SET body=x'00' WHERE seq=2")
        with self.assertRaisesRegex(engine.ReviewAbort, "Invalid progress"):
            job.run(self.live, self.invoke)

    def test_no_budget_refill(self):
        job = self.start(lines=5400, max_budget_usd=0.25)
        self.pause()
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)
        self.assertEqual(1, len(self.calls))

    def test_worker_wait_does_not_consume_the_invocation_timeout(self):
        job = self.start()
        class Worker:
            def begin_pass(inner, *args):
                pass

            def expect(inner, *args):
                self.now += job.policy["ai_timeout"] + 1

            def reply(inner, row):
                pass

        job.run(self.live, self.invoke, worker=Worker())
        self.assertEqual(len(job.plan), len(self.calls))
        self.assertEqual({job.policy["ai_timeout"]}, {c[1]["ai_timeout"] for c in self.calls})
        self.assertFalse(job.coverage()["uncertain"])

    def test_slow_intent_commit_does_not_consume_the_invocation_timeout(self):
        job = self.start()
        append = job._append
        def delayed(event):
            append(event)
            self.now += job.policy["ai_timeout"]
        job._append = delayed
        job.run(self.live, self.invoke)
        self.assertEqual(len(job.plan), len(self.calls))
        self.assertEqual({job.policy["ai_timeout"]}, {c[1]["ai_timeout"] for c in self.calls})
        self.assertFalse(job.coverage()["uncertain"])

    def test_resume_does_not_inherit_an_original_deadline(self):
        job = self.start(lines=5400)
        self.pause()
        self.now += self.policy["ai_timeout"]
        job.run(self.live, self.invoke)
        self.assertEqual(len(job.plan), len(self.calls))
        self.assertEqual({self.policy["ai_timeout"]}, {c[1]["ai_timeout"] for c in self.calls})

    def test_wrong_provider_or_missing_usage(self):
        job = self.start("codex")
        def bad(*args):
            value = self.invoke(*args)
            value["receipt"]["usage"] = {}
            return value
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, bad)
        self.assertEqual(0, job.coverage()["validated"])

    def test_forecast_is_separate(self):
        job = self.start()
        self.assertEqual({"bundle": 20, "callers": 1}, recovery.preflight(self.policy, self.bundle, [20, 1]))
        self.assertEqual(0, job.coverage()["validated"])
        with self.assertRaises(engine.ReviewAbort):
            recovery.preflight(self.policy, self.bundle, [1, float("nan")])

    def test_local_sink_reopens_without_inference(self):
        job = self.start()
        job.run(self.live, self.invoke)
        first = recovery.LocalSink(job)
        key = job.publish(self.live, first)
        first.close()
        second = recovery.LocalSink(job)
        self.addCleanup(second.close)
        self.assertEqual(key, job.publish(self.live, second))
        self.assertEqual(1, second.db.execute("SELECT COUNT(*) FROM results").fetchone()[0])
        self.assertEqual(2, len(self.calls))

    def test_changed_head_before_write(self):
        job = self.start()
        job.run(self.live, self.invoke)
        sink = Sink()
        def move(key):
            self.ctx["head"] = "b" * 40
        sink.read = move
        with self.assertRaises(engine.ReviewAbort):
            job.publish(self.live, sink)
        self.assertEqual(0, sink.writes)

    def test_wrong_provider(self):
        job = self.start()
        def wrong(*args):
            value = self.invoke(*args)
            value["receipt"]["provider"] = "codex"
            return value
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, wrong)
        self.assertTrue(job.coverage()["uncertain"])

    def test_dead_supervisor_hides_progress(self):
        job = self.start()
        self.pause()
        self.assertEqual({"validated": 1, "required": 2, "uncertain": False}, job.coverage())
        job.owner = os.getpid() + 1
        with self.assertRaises(engine.ReviewAbort):
            job.coverage()
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)
        self.assertEqual(1, len(self.calls))
        job.owner = os.getpid()
        self.assertEqual(1, job.coverage()["validated"])

    def test_late_reply_cannot_be_committed_replayed_or_published(self):
        job = self.start()
        def slow(*args):
            self.now += self.policy["ai_timeout"] + 1
            return self.invoke(*args)
        with self.assertRaises(engine.ProviderTimeoutAbort):
            job.run(self.live, slow)
        self.assertTrue(job.coverage()["uncertain"])
        self.assertEqual(0, job.coverage()["validated"])
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)
        sink = Sink()
        with self.assertRaises(engine.ReviewAbort):
            job.publish(self.live, sink)
        self.assertEqual((1, 0), (len(self.calls), sink.writes))
        job.close()
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)

    def test_changed_patch(self):
        job = self.start()
        self.pause()
        self.bundle.store.patch(0).write_bytes(b"altered")
        with self.assertRaises(engine.ReviewAbort):
            job.run(self.live, self.invoke)
        self.assertEqual(1, len(self.calls))

    def test_forecast_overflow_does_not_change_progress(self):
        job = self.start("codex", 5400)
        for values in ([10**600], [1e308, 1e308]):
            estimates = values + [0] * (len(job.plan) - len(values))
            with self.subTest(count=len(values)), self.assertRaisesRegex(engine.ReviewAbort, "Invalid review forecast"):
                recovery.preflight(self.policy, self.bundle, estimates)
        self.assertEqual(0, job.coverage()["validated"])
        self.assertFalse(self.calls)
