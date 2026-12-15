# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline, same-supervisor recovery. No Actions entry point or live publication authority.

Only the trusted supervisor owns this object. Workers receive a prompt and limits,
never this object, its journal, or the other strategy's answers. A new supervisor
cannot import a journal. In-flight work without a validated reply is terminal.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import threading
import sqlite3
import tempfile
import time

from . import review_engine as engine
from .review_errors import ReviewAbort
from .review_jobs import validate_locations


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def required_plan(policy, bundle):
    """One ordered entry per required native call, independent of provider."""
    strategies = policy["passes"]
    if not strategies or len(set(strategies)) != len(strategies) or not bundle["sections"]:
        raise ReviewAbort("Empty or ambiguous review plan")
    return [(s, kind, i) for s in strategies for kind, i in engine.expected_plan(bundle)]


def preflight(policy, bundle, estimates):
    """Advisory per-invocation estimates, never usage receipts or admission."""
    plan = required_plan(policy, bundle)
    try:
        if len(estimates) != len(plan) or any(
                type(n) not in (float, int) or not math.isfinite(n) or n < 0 for n in estimates):
            raise ReviewAbort("Invalid review forecast")
        return {s: math.fsum(n for (strategy, _, _), n in zip(plan, estimates) if strategy == s)
                for s in policy["passes"]}
    except OverflowError:
        raise ReviewAbort("Invalid review forecast") from None


class LocalSink:
    """One private local result per digest. No external or review-gate markers."""

    def __init__(self, supervisor):
        self.db = sqlite3.connect(supervisor.path.with_name("offline.sqlite"))
        self.db.execute("CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY, body BLOB)")

    def read(self, key):
        row = self.db.execute("SELECT body FROM results WHERE id=?", (key,)).fetchone()
        return row[0] if row else None

    def create_once(self, key, body):
        with self.db:
            self.db.execute("INSERT INTO results VALUES(?,?) ON CONFLICT(id) DO NOTHING", (key, body))

    def close(self):
        self.db.close()


class Supervisor:
    def __init__(self, directory, context, policy, bundle, *, clock=time.monotonic):
        self.context, self.policy, self.bundle = context, policy, bundle
        self.clock, self.owner = clock, os.getpid()
        self.key = secrets.token_bytes(32)
        self.slot = threading.Lock()
        self._stop = None
        self.plan = required_plan(policy, bundle)
        self.binding = self._binding()
        if (any(not re.fullmatch("[0-9a-f]{40}", context[k]) for k in ("base", "head", "reviewer"))
                or any(type(context[k]) is not int or context[k] <= 0 for k in ("number", "command", "run"))
                or not context["repository"] or context["attempt"] != 1
                or type(context["attempt"]) is not int
                or any(context[k] != bundle[k] for k in ("head", "base"))
                or bundle["root"] != engine.manifest_root(bundle)):
            raise ReviewAbort("Invalid job identity")
        self.store = bundle.store.directory.resolve()
        checkout = self.store.parent.parent
        self.checkout = checkout
        if (self.store != engine.sections.Store.for_checkout(checkout).directory
                or engine.git(checkout, "rev-parse", "HEAD").strip() != context["head"]):
            raise ReviewAbort("Unbound review checkout")
        if Path(directory).resolve().is_relative_to(checkout):
            raise ReviewAbort("Keep the supervisor outside the checkout")
        self.path = Path(tempfile.mkdtemp(dir=directory)) / "progress.sqlite"
        self.db = sqlite3.connect(self.path, timeout=0)
        self.db.execute("PRAGMA locking_mode=EXCLUSIVE")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE journal(seq INTEGER PRIMARY KEY, body BLOB, tag BLOB)")
        self.tip = self.binding
        self._append({"job": self.binding.hex()})

    def close(self):
        self.db.close()
        self.key = None

    def _binding(self):
        return hashlib.sha256(encode([self.context, self.policy, self.bundle, self.plan])).digest()

    def _identity(self):
        """The in-memory supervisor, not a forked or closed copy, still bound to this job."""
        if (self.owner != os.getpid() or not self.key or self._binding() != self.binding
                or self.bundle.store.directory.resolve() != self.store
                or engine.git(self.checkout, "rev-parse", "HEAD").strip() != self.context["head"]):
            raise ReviewAbort("Review job identity changed")

    def _check(self, live):
        self._identity()
        if encode(live()) != encode(self.context):
            raise ReviewAbort("Review job identity changed")

    def _read(self):
        tag, events = self.binding, []
        for seq, body, saved in self.db.execute("SELECT * FROM journal ORDER BY seq"):
            tag = hmac.digest(self.key, tag + body, "sha256")
            if seq != len(events) + 1 or not hmac.compare_digest(tag, saved):
                raise ReviewAbort("Invalid progress journal")
            events.append(json.loads(body))
        if tag != self.tip:
            raise ReviewAbort("Progress journal rolled back")
        return events[1:]

    def _append(self, event):
        body = encode(dict(event, monotonic=self.clock(), previous=self.tip.hex()))
        tag = hmac.digest(self.key, self.tip + body, "sha256")
        with self.db:
            self.db.execute("INSERT INTO journal(body,tag) VALUES(?,?)", (body, tag))
        self.tip = tag

    def _records(self):
        events = self._read()
        if len(events) % 2:
            raise ReviewAbort("Unknown invocation outcome; refusing to repeat it")
        return [event["record"] for event in events[1::2]]

    def coverage(self):
        self._identity()
        events = self._read()
        return {"validated": len(events) // 2, "required": len(self.plan),
                "uncertain": bool(len(events) % 2)}

    def run(self, live, invoke, *, after_commit=None, worker=None):
        """Restart a worker at a validated boundary. A send is never replayed."""
        if not self.slot.acquire(blocking=False):
            raise ReviewAbort("An inference worker is active")
        try:
            if self._stop is not None:
                raise ReviewAbort("A stopped review cannot resume")
            return self._drive(live, invoke, after_commit, worker)
        except ReviewAbort as error:
            reason = engine.reliability.reason(error)
            if reason in engine.reliability.LIMITS:
                self._stop = reason
            raise
        finally:
            self.slot.release()

    def _drive(self, live, invoke, after_commit, worker):
        self._check(live)
        engine.sections.reconstruct(self.bundle, self.bundle.store)
        records = self._records()
        width = len(engine.expected_plan(self.bundle))
        for index, strategy in enumerate(self.policy["passes"]):
            offset = index * width
            prefix = records[offset:offset + width]
            engine.validate_prefix(prefix, self.policy, self.bundle, strategy, True)
            if len(prefix) == width and worker is None:
                continue
            start = self._read()[2 * offset]["start"] if prefix else self.clock()
            cursor = 0

            if worker is not None:
                # The fresh interpreter would otherwise start its own wall clock.
                worker.begin_pass(start, len(prefix))

            def bounded(current):
                remaining = start + self.policy["ai_timeout"] - self.clock()
                if remaining <= 0:
                    raise engine.ProviderTimeoutAbort("Original pass deadline expired")
                return dict(current, ai_timeout=min(current["ai_timeout"], remaining))

            def send(current, prompt, schema, validator, key):
                nonlocal cursor
                if cursor >= len(prefix):
                    self._check(live)
                    if len(self._records()) != offset + cursor:
                        raise ReviewAbort("Progress changed before invocation")
                    current = bounded(current)
                if worker is not None:
                    worker.expect(strategy, current, prompt, schema, key)
                    self._check(live)
                if cursor < len(prefix):
                    prior = prefix[cursor]
                    cursor += 1
                    return {"output": prior["output"], "receipt": prior["receipt"]}
                # Both worker synchronization and a durable write can consume the
                # remaining time. Never dispatch with a pre-wait time sample.
                if worker is not None:
                    current = bounded(current)
                self._append({"start": start, "intent": self.plan[offset + cursor]})
                cursor += 1
                return invoke(strategy, bounded(current), prompt, schema, validator, key)

            stream = engine.pass_checkpoints(self.policy, self.bundle, strategy, None, send,
                                             clock=lambda: start if cursor <= len(prefix) else self.clock())
            for ordinal, row in enumerate(stream):
                if ordinal < len(prefix):
                    if encode(row) != encode(prefix[ordinal]):
                        raise ReviewAbort("Reconstructed invocation differs from checkpoint")
                    if worker is not None:
                        worker.reply(row)
                    continue
                self._check(live)
                if self.clock() > start + self.policy["ai_timeout"]:
                    raise engine.ProviderTimeoutAbort("Late result after pass deadline")
                # The iterator validated and charged this receipt. Persist both together.
                self._read()
                self._append({"record": row})
                if after_commit:
                    after_commit()
                if worker is not None:
                    worker.reply(row)
        return self.result(live)

    def incomplete(self, live):
        """Validate the finished prefix for inspection only, without a pass receipt."""
        self._check(live)
        if self._stop is None:
            raise ReviewAbort("No confirmed limit stop")
        engine.sections.reconstruct(self.bundle, self.bundle.store)
        events = self._read()
        # Discard only the unpaired intent in this read-only view. It stays
        # terminal in the journal and cannot be replayed by a worker.
        rows = [entry["record"] for entry in events[1::2]]
        width = len(engine.expected_plan(self.bundle))
        by_pass = {strategy: rows[i * width:(i + 1) * width]
                   for i, strategy in enumerate(self.policy["passes"])}
        findings = engine.merge_findings(row["output"]["findings"] for row in rows)
        result = dict(stopped=self._stop, invocations=by_pass, findings=findings)
        engine.validate_stopped(result, self.policy, self.bundle, prompts=True)
        validate_locations(result, self.checkout, self.context["head"])
        self._check(live)
        return result

    def result(self, live):
        self._check(live)
        if self._stop is not None:
            raise ReviewAbort("A stopped review cannot publish")
        engine.sections.reconstruct(self.bundle, self.bundle.store)
        rows = self._records()
        if len(rows) != len(self.plan):
            raise ReviewAbort("Review is incomplete")
        width = len(engine.expected_plan(self.bundle))
        passes = [(s, rows[i:i + width]) for i, (s, _, _) in enumerate(self.plan) if i % width == 0]
        result = engine.combine_results(self.policy, passes)
        engine.validate_result(result, self.policy, self.bundle, prompts=True)
        return result

    def publish(self, live, sink):
        """The offline sink must implement atomic create-if-absent and exact reads."""
        result = self.result(live)
        validate_locations(result, self.checkout, self.context["head"])
        body = encode({"offline": True, "binding": self.binding.hex(), "result": result})
        key = hashlib.sha256(body).hexdigest()
        previous = sink.read(key)
        if previous is None:
            self._check(live)
            sink.create_once(key, body)
        elif previous != body:
            raise ReviewAbort("Conflicting local publication")
        if sink.read(key) != body:
            raise ReviewAbort("Unverified local publication")
        self._check(live)
        return key
