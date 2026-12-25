# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline continuation through infer. Only a living controller can start a successor."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import signal
import threading
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import review_engine as e, review_jobs as j, review_recovery as rec
from scripts import test_review_jobs as fixtures


def digest(value):
    return hashlib.sha256(rec.encode(value)).hexdigest()


def request(strategy, current, prompt, schema, key):
    return digest([strategy, current, prompt, schema, key])


def infer():
    wire = sys.stdout.buffer
    workspace, checkout, config = map(Path, sys.argv[1:])
    e.CONFIG = config
    plan, result = workspace / "plan.json", workspace / "result.json"
    checkpoints = e.pass_checkpoints
    pass_order = list(e.policy(os.environ["REVIEW_DEPTH"])["passes"])
    turn = {"next": 0}
    turn_ready = threading.Condition()

    def anchored(settings, bundle, strategy, head, invoke, *, clock=None, progress=None, **kwargs):
        idx = pass_order.index(strategy)
        with turn_ready:
            while turn["next"] != idx:
                turn_ready.wait()
            try:
                raw = sys.stdin.buffer.readline(128)
                if not raw.endswith(b"\n"):
                    raise BrokenPipeError
                try:
                    start_text, prefix_text = raw[:-1].decode().split()
                    start, prefix = float(start_text), int(prefix_text)
                    if (not math.isfinite(start) or not re.fullmatch(r"-?(?:\d+|\d+\.\d+)", start_text)
                            or not re.fullmatch(r"\d+", prefix_text)):
                        raise ValueError
                except (UnicodeError, ValueError):
                    raise e.ReviewAbort("Worker pass anchor is invalid") from None

                # The supervisor times each fresh send. Replaying a prefix never uses its old start.
                return list(checkpoints(settings, bundle, strategy, head, invoke, progress=progress))
            finally:
                turn["next"] += 1
                turn_ready.notify_all()

    def exchange(settings, bundle, strategy, *args, prompt, schema, output_key, **kwargs):
        claimed = settings["ai_timeout"]
        wire.write(request(strategy, settings, prompt, schema, output_key).encode()
                   + b" " + repr(claimed).encode() + b"\n")
        wire.flush()
        return e.strict_json(sys.stdin.buffer.readline(8 << 20).decode())

    class Staged:
        def stage_head(self, source, directory):
            return source  # Already a disposable copy with a separate section store.

    sys.argv = ["review_jobs.py", "infer", "--input", str(plan), "--output", str(result),
                "--head", str(checkout)]
    with contextlib.redirect_stdout(sys.stderr), patch.object(e, "run_claude", exchange), \
            patch.object(e, "run_codex", exchange), patch.object(e, "pass_checkpoints", anchored), \
            patch.object(socket.socket, "connect", side_effect=AssertionError), \
            patch.object(j, "codex_sessions", return_value=(Staged(), workspace)):
        return j.main()


def source():
    return digest([(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
                   for p in sorted(Path(__file__).parent.glob("*.py"))])


class Continuation:
    """Test-only controller. No external endpoint, job import or provider client."""
    def __init__(self, job, plan, profile):
        self.job = job
        self.plan = rec.encode(plan)
        self.profile = Path(profile)
        self.config = e.CONFIG
        self.parent = os.getppid()
        self.lock = threading.Lock()
        self.terminal = False
        self.calls = []
        self.deadlines = []
        self.pids = []
        self.identity = self.measure()
        if (rec.encode(plan["bundle"]) != rec.encode(job.bundle)
                or dict(plan["context"], **{k: job.context[k] for k in ("run", "attempt", "command")})
                != job.context or plan["kind"] != "review" or plan["scope"]["kind"] != "full"
                or job.policy != e.policy(job.context["depth"])):
            raise e.ReviewAbort("Unbound continuation")
        job._check(lambda: job.context)
        # One admission per identity in this private controller directory.
        anchor = job.path.parent.parent / ("admitted-" + digest(job.context))
        try:
            with anchor.open("x") as stream:
                stream.write(self.identity)
        except FileExistsError:
            raise e.ReviewAbort("Attempt already admitted") from None

    def measure(self):
        return digest([os.uname().nodename, Path("/proc/sys/kernel/random/boot_id").read_text(),
                       self.job.binding.hex(), hashlib.sha256(self.plan).hexdigest(),
                       hashlib.sha256(self.profile.read_bytes()).hexdigest(),
                       hashlib.sha256(self.config.read_bytes()).hexdigest(), source()])

    def begin_pass(self, start, prefix):
        pending = memoryview(f"{start!r} {prefix}\n".encode())
        while pending:
            written = self.child.stdin.write(pending)
            if not written:
                raise BrokenPipeError
            pending = pending[written:]

    def expect(self, strategy, current, prompt, schema, key):
        if not select.select([self.child.stdout], [], [], 30)[0]:
            raise e.ReviewAbort("Missing worker request")
        received = self.child.stdout.readline(128)
        if not received:
            raise BrokenPipeError
        token, separator, claimed = received.partition(b" ")
        if (not received.endswith(b"\n") or not separator
                or token != request(strategy, current, prompt, schema, key).encode()
                or not re.fullmatch(rb"-?(?:\d+|\d+\.\d+)", claimed[:-1])):
            raise e.ReviewAbort("Worker request changed")
        advertised = float(claimed[:-1])
        limit = current["ai_timeout"]
        if not math.isfinite(advertised) or not math.isfinite(limit) or advertised != limit:
            raise e.ReviewAbort("Worker invocation timeout differs")
        self.deadlines.append(advertised)

    def reply(self, row):
        pending = memoryview(rec.encode({"output": row["output"], "receipt": row["receipt"]}) + b"\n")
        while pending:
            written = self.child.stdin.write(pending)
            if not written:
                raise BrokenPipeError
            pending = pending[written:]

    def respond(self, strategy, settings, prompt, *args):
        self.calls.append((strategy, digest(prompt), settings))
        return dict(receipt=dict(provider=settings["provider"], model=settings["model"], strategy=strategy,
                                 status="complete", turns=1, files_opened=[], cost_usd=0.05,
                                 usage=dict(input_tokens=100, output_tokens=15)),
                    output=dict(findings=[], questions=[]))

    def start(self, live, interrupt=None):
        if not self.lock.acquire(blocking=False):
            raise e.ReviewAbort("Worker slot unavailable")
        try:
            if self.terminal:
                raise e.ReviewAbort("Attempt is terminal")
            self.terminal = True
            with tempfile.TemporaryDirectory(dir=self.job.path.parent) as tmp:
                return self._start(Path(tmp), live, interrupt)
        finally:
            self.lock.release()

    def _start(self, root, live, interrupt):
        job, ctx = self.job, self.job.context

        def checked():
            if self.parent != os.getppid() or self.measure() != self.identity:
                raise e.ReviewAbort("Controller identity changed")
            return live()

        job._check(checked)
        job._records()
        checkout = root / "head"
        subprocess.run(["git", "clone", "--shared", "-q", str(job.checkout), str(checkout)],
                       check=True, stderr=subprocess.PIPE)
        if e.git(checkout, "rev-parse", "HEAD").strip() != ctx["head"]:
            raise e.ReviewAbort("Worker checkout changed")
        store = e.sections.Store.for_checkout(checkout)
        shutil.copytree(job.store, store.directory, ignore=shutil.ignore_patterns("ledger"))
        (store.directory / "ledger").mkdir()
        (root / "plan.json").write_bytes(self.plan)
        env = dict(PATH=os.defpath, HOME=str(root), GITHUB_REPOSITORY=ctx["repository"],
                   PR_NUMBER=str(ctx["number"]), REVIEW_HEAD=ctx["head"], REVIEW_BASE=ctx["base"],
                   REVIEW_PROFILE_PATH=str(self.profile), REVIEW_PROFILE_SHA=ctx["profile_sha"],
                   REVIEW_SOURCE_SHA=ctx["reviewer"], REVIEW_DEPTH=ctx["depth"],
                   REVIEW_LEARNINGS_IDENTITY=json.dumps(ctx["learnings"]),
                   GITHUB_RUN_ID=str(ctx["run"]), GITHUB_RUN_ATTEMPT="1")
        args = [sys.executable, "-B", "-m", "scripts.test_review_continuation", root, checkout, self.config]
        with subprocess.Popen(args, env=env, cwd=Path(__file__).resolve().parents[1],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as child:
            self.child = child
            self.pids.append(child.pid)

            def committed():
                if len(self.calls) == interrupt:
                    child.kill()
                    child.wait(timeout=5)

            try:
                expected = job.run(checked, self.respond, worker=self, after_commit=committed)
                if child.wait(timeout=30) or child.stdout.read(1):
                    raise e.ReviewAbort("Worker did not complete")
                actual = e.strict_json((root / "result.json").read_text())
                if rec.encode(actual["result"]) != rec.encode(expected):
                    raise e.ReviewAbort("Worker result differs")
                job._check(checked)
                return expected
            except BrokenPipeError:
                # Never recover a provider error, an ordinary failed exit, or an open intent.
                if child.wait(timeout=5) == -signal.SIGKILL and job._records():
                    job._check(checked)
                    self.terminal = False
                    raise InterruptedError from None
                raise e.ReviewAbort("Worker ended without a verified boundary") from None
            finally:
                if child.poll() is None:
                    child.kill()


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        case = fixtures.JobTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        if self._testMethodName in ("test_before_consolidation", "test_resume_does_not_shorten_ai_timeout",
                                   "test_small_turn_limit_sends_every_stage_with_the_full_turns"):
            if self._testMethodName != "test_small_turn_limit_sends_every_stage_with_the_full_turns":
                # Four stages need a read, structured output and a terminal turn each.
                case.config.write_text(case.config.read_text().replace("max_turns=10", "max_turns=12"))
            case.restage("old\n", "".join(f"value {i} = compute({i})\n" for i in range(4600)))
        j.prepare(case.head_dir, case.plan)
        plan = json.loads(case.plan.read_text())
        ctx = dict(plan["context"], run=123, command=9, attempt=1)
        bundle = j.bound_bundle(plan["bundle"], case.head_dir)
        self.job = rec.Supervisor(case.root, ctx, e.policy("default"), bundle)
        self.addCleanup(self.job.close)
        self.controller = Continuation(self.job, plan, case.profile)
        self.live = lambda: dict(ctx)

    def test_small_turn_limit_sends_every_stage_with_the_full_turns(self):
        count = len(self.job.bundle["sections"])
        self.assertEqual(3, count)
        self.controller.start(self.live)
        self.assertEqual(len(self.job.plan), len(self.controller.calls))   # every pass: sections plus consolidation
        self.assertEqual({self.job.policy["max_turns"]}, {s["max_turns"] for _, _, s in self.controller.calls})
        self.assertEqual(len(self.job.plan), self.job.coverage()["validated"])

    def test_before_consolidation(self):
        job, c = self.job, self.controller
        count = len(job.bundle["sections"])
        self.assertGreater(count, 1)
        with self.assertRaises(InterruptedError):
            c.start(self.live, count)
        self.assertEqual(count, job.coverage()["validated"])
        c.start(self.live)
        self.assertEqual(len(job.plan), len(c.calls))
        self.assertEqual(len(c.calls), len({(s, h) for s, h, _ in c.calls}))
        limits = c.calls[count][2]
        self.assertEqual(job.policy["max_turns"], limits["max_turns"])      # no turn carry-over
        self.assertEqual(job.policy["max_budget_usd"] - count * 0.05, limits["max_budget_usd"])  # budget is cumulative
        self.assertEqual(c.calls[0][2]["ai_timeout"], limits["ai_timeout"])

    def test_resume_does_not_shorten_ai_timeout(self):
        job, c = self.job, self.controller
        full = job.policy["ai_timeout"]
        with self.assertRaises(InterruptedError):
            c.start(self.live, 1)
        time.sleep(2)
        c.start(self.live)
        self.assertGreater(len(c.deadlines), 2)
        self.assertEqual({full}, {settings["ai_timeout"] for _, _, settings in c.calls})
        for advertised in c.deadlines:
            self.assertEqual(full, advertised)

    def test_controller_change(self):
        c = self.controller
        with self.assertRaises(InterruptedError):
            c.start(self.live, 1)
        c.parent += 1
        with self.assertRaises(e.ReviewAbort):
            c.start(self.live)
        self.assertEqual(1, len(c.pids))

    def test_successor(self):
        c = self.controller
        with self.assertRaises(InterruptedError):
            c.start(self.live, 1)
        self.assertEqual(c.start(self.live), self.job.result(self.live))
        self.assertEqual(2, len(set(c.pids)))
        self.assertEqual(2, len(c.calls))
        with self.assertRaises(e.ReviewAbort):
            c.start(self.live)

    def test_unknown(self):
        c = self.controller
        with patch.object(c, "respond", side_effect=TimeoutError) as send:
            with self.assertRaises(TimeoutError):
                c.start(self.live)
            with self.assertRaises(e.ReviewAbort):
                c.start(self.live)
            self.assertEqual(1, send.call_count)
            self.assertTrue(self.job.coverage()["uncertain"])

    def test_second_admission_denied(self):
        c = self.controller
        with self.assertRaisesRegex(e.ReviewAbort, "already admitted"):
            Continuation(self.job, json.loads(c.plan), c.profile)

    def test_wrong_request(self):
        c = self.controller
        with patch(__name__ + ".request", return_value="0" * 64):
            with self.assertRaisesRegex(e.ReviewAbort, "request changed"):
                c.start(self.live)
        self.assertFalse(c.calls)
        self.assertFalse(self.job.coverage()["uncertain"])

    def test_changed_head(self):
        c = self.controller
        with self.assertRaises(InterruptedError):
            c.start(self.live, 1)
        with self.assertRaises(e.ReviewAbort):
            c.start(lambda: dict(self.live(), head="e" * 40))
        self.assertEqual(1, len(c.pids))


if __name__ == "__main__":
    sys.exit(infer())
