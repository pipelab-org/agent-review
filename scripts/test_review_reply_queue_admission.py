# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for caller-side reply queue admission before the per-PR mutex.

Offline fixtures only: these tests exercise the real YAML caller/reusable job
gating, source-resolution script, and review_jobs.admit_reply_queue() CLI path
with in-memory GitHub API objects. They are not hosted GitHub Actions
scheduling proof.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import yaml

from scripts import agent_review_contract as contract
from scripts import review_followups as followups
from scripts import review_jobs as jobs

ROOT = Path(__file__).resolve().parents[1]
CALLER_PATH = ROOT / ".github/workflows/agent-review.yaml"
EXAMPLE_PATH = ROOT / "examples/pipelock/agent-review.yaml"
REUSABLE_PATH = ROOT / ".github/workflows/agent-review-reusable.yaml"
SHA = "a" * 40
BASE_SHA = "b" * 40
HEAD_SHA = "c" * 40


def _load_yaml(path: Path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _eval_gh_expr(expr: str, ctx: dict):
    """Minimal recursive-descent evaluator for GitHub Actions expressions used in
    caller/reusable `if:` and `concurrency.group` fields (not a full emulator)."""
    text = expr.strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2].strip()

    tokens = re.findall(
        r"&&|\|\||==|!=|[()!,]|'(?:''|[^'])*'|True|False|true|false|[0-9]+|[A-Za-z_][A-Za-z0-9_.-]*",
        text,
    )
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take(expected=None):
        nonlocal pos
        tok = peek()
        if expected is not None and tok != expected:
            raise AssertionError(f"Expected {expected!r}, got {tok!r} in {expr!r}")
        pos += 1
        return tok

    def truthy(val):
        if val is None or val is False or val == 0 or val == "":
            return False
        return True

    def gh_eq(a, b):
        if isinstance(a, str) and isinstance(b, str):
            return a.lower() == b.lower()
        return a == b

    def lookup(path_str: str):
        cur = ctx
        for part in path_str.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return ""
        return cur

    def parse_or():
        val = parse_and()
        while peek() == "||":
            take("||")
            rhs = parse_and()
            val = val if truthy(val) else rhs
        return val

    def parse_and():
        val = parse_cmp()
        while peek() == "&&":
            take("&&")
            rhs = parse_cmp()
            val = rhs if truthy(val) else val
        return val

    def parse_cmp():
        val = parse_unary()
        while peek() in ("==", "!="):
            op = take()
            rhs = parse_unary()
            eq = gh_eq(val, rhs)
            val = eq if op == "==" else not eq
        return val

    def parse_unary():
        if peek() == "!":
            take("!")
            return not truthy(parse_unary())
        return parse_primary()

    def parse_primary():
        tok = peek()
        if tok == "(":
            take("(")
            val = parse_or()
            take(")")
            return val
        if tok is None:
            raise AssertionError(f"Unexpected end of expression: {expr!r}")
        take()
        if tok.startswith("'"):
            return tok[1:-1].replace("''", "'")
        if tok in ("true", "True"):
            return True
        if tok in ("false", "False"):
            return False
        if tok.isdigit():
            return int(tok)
        if peek() == "(":
            take("(")
            args = []
            if peek() != ")":
                args.append(parse_or())
                while peek() == ",":
                    take(",")
                    args.append(parse_or())
            take(")")
            name = tok.lower()
            if name == "cancelled":
                return bool(ctx.get("_cancelled", False))
            if name == "always":
                return True
            if name == "startswith":
                return str(args[0]).lower().startswith(str(args[1]).lower())
            if name == "contains":
                haystack, needle = args
                if isinstance(haystack, list):
                    return any(gh_eq(item, needle) for item in haystack)
                return str(needle).lower() in str(haystack).lower()
            if name == "fromjson":
                return json.loads(args[0])
            if name == "format":
                fmt = str(args[0])
                for idx, item in enumerate(args[1:]):
                    fmt = fmt.replace("{" + str(idx) + "}", str(item))
                return fmt
            raise AssertionError(f"Unsupported function {tok!r} in {expr!r}")
        return lookup(tok)

    result = parse_or()
    if pos != len(tokens):
        raise AssertionError(f"Trailing tokens {tokens[pos:]!r} in {expr!r}")
    return result


def _eval_concurrency_group(reusable_workflow: dict, ctx: dict) -> str:
    template = reusable_workflow["concurrency"]["group"]
    return re.sub(
        r"\$\{\{(.*?)\}\}",
        lambda match: str(_eval_gh_expr(match.group(1), ctx)),
        template,
    )


class _FakeComment:
    def __init__(self, cid: int, body: str, user: dict, raw_data: dict):
        self.id = cid
        self.body = body
        self.user = NS(**user)
        self.raw_data = dict(raw_data)


class _FakePR:
    def __init__(self, number: int, repo_name: str, *, state="open", fork=False,
                 head_repo=None, base_repo=None, head_sha=HEAD_SHA, base_sha=BASE_SHA):
        self.number = number
        self.state = state
        self.head = NS(
            sha=head_sha,
            repo=None if head_repo == "NONE" else NS(full_name=head_repo or repo_name, fork=fork),
        )
        self.base = NS(
            sha=base_sha,
            repo=NS(full_name=base_repo or repo_name),
        )
        self.issue_comments: dict[int, _FakeComment] = {}
        self.review_comments: dict[int, _FakeComment] = {}

    def get_issue_comment(self, cid: int):
        if cid not in self.issue_comments:
            raise RuntimeError("comment not found")
        return self.issue_comments[cid]

    def get_review_comment(self, cid: int):
        if cid not in self.review_comments:
            raise RuntimeError("review comment not found")
        return self.review_comments[cid]


class _FakeRepo:
    def __init__(self, full_name: str, pr: _FakePR, *, owner_type="Organization"):
        self.full_name = full_name
        owner_login = full_name.split("/", 1)[0]
        self.owner = NS(type=owner_type, login=owner_login)
        self._prs = {pr.number: pr}

    def get_pull(self, number: int):
        if number not in self._prs:
            raise RuntimeError("pr not found")
        return self._prs[number]


class _FakeRequester:
    def __init__(self, responses: dict):
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    def requestJsonAndCheck(self, method: str, path: str):
        self.calls.append((method, path))
        value = self.responses.get(path)
        if isinstance(value, Exception):
            raise value
        if value is None:
            raise RuntimeError("404 not found")
        return {}, value


class ReplyQueueAdmissionCLITests(unittest.TestCase):
    """Exercise the real `review_jobs.py admit-reply-queue` CLI through `_reply_actor`."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.event_path = self.root / "event.json"
        self.output_path = self.root / "github_output"
        self.repo_name = "pipelab-org/pipelock"
        self.pr = _FakePR(42, self.repo_name)
        self.repo = _FakeRepo(self.repo_name, self.pr)
        self.member_user = {"login": "alice", "id": 9001, "type": "User"}
        self.outsider_user = {"login": "mallory", "id": 9002, "type": "User"}
        self.membership_responses: dict[str, object] = {
            "/orgs/pipelab-org/memberships/alice": {
                "state": "active",
                "user": {"login": "alice", "id": 9001},
            }
        }
        self.used_tokens: list[str] = []

    def _make_pr_ask_event(self, user: dict, body="/ask Why?", association="MEMBER", cid=501,
                           pr_number=42, live_body=None, live_issue_url=None):
        raw = {
            "id": cid,
            "body": body,
            "author_association": association,
            "issue_url": f"https://api.github.com/repos/{self.repo_name}/issues/{pr_number}",
            "created_at": "2027-01-01T10:00:00Z",
            "updated_at": "2027-01-01T10:00:00Z",
            "user": dict(user),
        }
        live_raw = dict(raw)
        if live_body is not None:
            live_raw["body"] = live_body
        if live_issue_url is not None:
            live_raw["issue_url"] = live_issue_url
        self.pr.issue_comments[cid] = _FakeComment(cid, live_raw["body"], user, live_raw)
        return {
            "action": "created",
            "repository": {"full_name": self.repo_name},
            "issue": {"number": pr_number, "pull_request": {"url": f"https://api.github.com/repos/{self.repo_name}/pulls/{pr_number}"}},
            "comment": raw,
        }

    def _make_review_comment_event(self, user: dict, body="/ask Why?", association="MEMBER",
                                   cid=601, in_reply_to_id=600, pr_number=42, live_body=None):
        raw = {
            "id": cid,
            "body": body,
            "author_association": association,
            "in_reply_to_id": in_reply_to_id,
            "pull_request_review_id": 77,
            "commit_id": HEAD_SHA,
            "original_commit_id": HEAD_SHA,
            "path": "app.py",
            "created_at": "2027-01-01T10:00:00Z",
            "updated_at": "2027-01-01T10:00:00Z",
            "pull_request_url": f"https://api.github.com/repos/{self.repo_name}/pulls/{pr_number}",
            "user": dict(user),
        }
        live_raw = dict(raw)
        if live_body is not None:
            live_raw["body"] = live_body
        self.pr.review_comments[cid] = _FakeComment(cid, live_raw["body"], user, live_raw)
        return {
            "action": "created",
            "repository": {"full_name": self.repo_name},
            "pull_request": {"number": pr_number},
            "comment": raw,
        }

    def _run_cli(self, event: dict, *, event_name="issue_comment", actor=None, actor_id=None,
                 triggering_actor=None, run_attempt="1", pr_number="42", org_token="org-secret"):
        self.event_path.write_text(json.dumps(event), encoding="utf-8")
        if self.output_path.exists():
            self.output_path.unlink()
        user = event["comment"]["user"]
        env = {
            "GITHUB_EVENT_PATH": str(self.event_path),
            "GITHUB_EVENT_NAME": event_name,
            "GITHUB_REPOSITORY": self.repo_name,
            "GITHUB_ACTOR": user["login"] if actor is None else actor,
            "GITHUB_ACTOR_ID": str(user["id"]) if actor_id is None else str(actor_id),
            "GITHUB_TRIGGERING_ACTOR": user["login"] if triggering_actor is None else triggering_actor,
            "GITHUB_RUN_ATTEMPT": run_attempt,
            "GITHUB_TOKEN": "gh-token-secret",
            "GITHUB_OUTPUT": str(self.output_path),
            "PR_NUMBER": pr_number,
        }
        if org_token is not None:
            env["ORG_MEMBERS_TOKEN"] = org_token

        requester = _FakeRequester(self.membership_responses)

        def fake_github_client(auth, base_url, **kwargs):
            self.used_tokens.append(auth.token)
            return NS(get_repo=lambda name: self.repo, requester=requester)

        stderr = io.StringIO()
        stdout = io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(jobs.reliability, "github_client", side_effect=fake_github_client),
            patch("sys.argv", ["review_jobs.py", "admit-reply-queue"]),
            patch("sys.stderr", stderr),
            patch("sys.stdout", stdout),
        ):
            code = jobs.main()
        output = self.output_path.read_text(encoding="utf-8") if self.output_path.exists() else ""
        return code, output, stderr.getvalue()

    def test_active_members_with_member_none_or_contributor_association_are_admitted(self):
        for association in ("MEMBER", "NONE", "CONTRIBUTOR"):
            with self.subTest(surface="pr_ask", association=association):
                event = self._make_pr_ask_event(self.member_user, "/ask Explain this", association=association)
                code, output, stderr = self._run_cli(event, event_name="issue_comment")
                self.assertEqual(0, code, stderr)
                self.assertEqual("admitted=true\n", output)
            with self.subTest(surface="thread_resolve", association=association):
                event = self._make_review_comment_event(self.member_user, "/resolve", association=association, in_reply_to_id=600)
                code, output, stderr = self._run_cli(event, event_name="pull_request_review_comment")
                self.assertEqual(0, code, stderr)
                self.assertEqual("admitted=true\n", output)
            with self.subTest(surface="line_ask", association=association):
                event = self._make_review_comment_event(self.member_user, "/ask Why?", association=association, in_reply_to_id=None)
                code, output, stderr = self._run_cli(event, event_name="pull_request_review_comment")
                self.assertEqual(0, code, stderr)
                self.assertEqual("admitted=true\n", output)
        self.assertIn("org-secret", self.used_tokens)

    def test_exact_josh_exception_is_admitted_with_owner_or_none_association(self):
        self.repo.owner.type = "User"
        self.membership_responses.clear()
        for association in ("OWNER", "NONE", "MEMBER"):
            with self.subTest(association=association):
                event = self._make_pr_ask_event(followups.JOSH, "/ask Status?", association=association)
                code, output, stderr = self._run_cli(event, event_name="issue_comment", org_token=None)
                self.assertEqual(0, code, stderr)
                self.assertEqual("admitted=true\n", output)

    def test_nonmember_with_spoofed_member_association_is_denied(self):
        event = self._make_pr_ask_event(self.outsider_user, "/ask Spoofed", association="MEMBER")
        # 404 from org membership endpoint fails closed without leaking tokens.
        code, output, stderr = self._run_cli(event, event_name="issue_comment")
        self.assertEqual(1, code)
        self.assertEqual("", output)
        self.assertNotIn("org-secret", stderr)
        self.assertNotIn("gh-token-secret", stderr)

        # Non-active / mismatched membership response fails closed with FollowupAbort.
        self.membership_responses["/orgs/pipelab-org/memberships/mallory"] = {"state": "pending", "user": {"login": "mallory", "id": 9002}}
        code, output, stderr = self._run_cli(event, event_name="issue_comment")
        self.assertEqual(1, code)
        self.assertEqual("", output)
        self.assertIn("not a current organization member", stderr)
        self.assertNotIn("org-secret", stderr)
        self.assertNotIn("gh-token-secret", stderr)

    def test_actor_identity_spoofs_and_rerun_attempts_are_denied(self):
        base = self._make_pr_ask_event(self.member_user, "/ask Hi", association="MEMBER")
        for label, kwargs in (
            ("wrong_actor", {"actor": "mallory"}),
            ("wrong_actor_id", {"actor_id": "99999"}),
            ("wrong_triggering_actor", {"triggering_actor": "mallory"}),
            ("rerun_attempt", {"run_attempt": "2"}),
        ):
            with self.subTest(label=label):
                code, output, _ = self._run_cli(base, **kwargs)
                self.assertEqual(1, code)
                self.assertEqual("", output)
        spoof_josh = dict(followups.JOSH, id=999999)
        event = self._make_pr_ask_event(spoof_josh, "/ask Hi", association="OWNER")
        code, output, _ = self._run_cli(event)
        self.assertEqual(1, code)
        self.assertEqual("", output)

    def test_comment_binding_pr_fork_closed_and_command_mismatches_are_denied(self):
        # Edited body
        edited = self._make_pr_ask_event(self.member_user, "/ask Original", live_body="/ask Edited")
        code, output, _ = self._run_cli(edited)
        self.assertEqual(1, code)
        self.assertEqual("", output)

        # Wrong issue_url binding
        wrong_url = self._make_pr_ask_event(
            self.member_user, "/ask Hi",
            live_issue_url=f"https://api.github.com/repos/{self.repo_name}/issues/99",
        )
        code, output, _ = self._run_cli(wrong_url)
        self.assertEqual(1, code)
        self.assertEqual("", output)

        # Wrong PR_NUMBER env vs event PR
        good = self._make_pr_ask_event(self.member_user, "/ask Hi")
        code, output, _ = self._run_cli(good, pr_number="99")
        self.assertEqual(1, code)
        self.assertEqual("", output)

        # Non-command prefix /asking
        asking = self._make_pr_ask_event(self.member_user, "/asking not a command")
        code, output, _ = self._run_cli(asking)
        self.assertEqual(1, code)
        self.assertEqual("", output)

        # /resolve on PR comment or line_ask is refused
        pr_resolve = self._make_pr_ask_event(self.member_user, "/resolve")
        code, output, _ = self._run_cli(pr_resolve, event_name="issue_comment")
        self.assertEqual(1, code)
        self.assertEqual("", output)

        line_resolve = self._make_review_comment_event(self.member_user, "/resolve", in_reply_to_id=None)
        code, output, _ = self._run_cli(line_resolve, event_name="pull_request_review_comment")
        self.assertEqual(1, code)
        self.assertEqual("", output)

        # Fork PR and closed PR are refused
        for label, attrs in (("fork", {"fork": True}), ("closed", {"state": "closed"})):
            with self.subTest(label=label):
                self.pr = _FakePR(42, self.repo_name, **attrs)
                self.repo = _FakeRepo(self.repo_name, self.pr)
                ev = self._make_pr_ask_event(self.member_user, "/ask Hi")
                code, output, _ = self._run_cli(ev)
                self.assertEqual(1, code)
                self.assertEqual("", output)

    def test_revoked_membership_and_api_errors_fail_closed(self):
        for label, response in (
            ("pending_membership", {"state": "pending", "user": {"login": "alice", "id": 9001}}),
            ("wrong_member_id", {"state": "active", "user": {"login": "alice", "id": 12345}}),
            ("api_error", RuntimeError("PRIVATE_API_TOKEN_LEAK")),
        ):
            with self.subTest(label=label):
                self.membership_responses["/orgs/pipelab-org/memberships/alice"] = response
                ev = self._make_pr_ask_event(self.member_user, "/ask Hi", association="NONE")
                code, output, stderr = self._run_cli(ev)
                self.assertEqual(1, code)
                self.assertEqual("", output)
                self.assertNotIn("PRIVATE_API_TOKEN_LEAK", stderr)

    def test_toctou_between_queue_admission_and_reusable_check_reply_actor_fails_closed(self):
        # First admission succeeds for concealed org member.
        ev = self._make_pr_ask_event(self.member_user, "/ask Hi", association="NONE")
        code, output, stderr = self._run_cli(ev)
        self.assertEqual(0, code, stderr)
        self.assertEqual("admitted=true\n", output)

        # Membership is revoked while waiting in the per-PR queue.
        self.membership_responses["/orgs/pipelab-org/memberships/alice"] = RuntimeError("404")
        requester = _FakeRequester(self.membership_responses)
        env = {
            "GITHUB_EVENT_PATH": str(self.event_path),
            "GITHUB_EVENT_NAME": "issue_comment",
            "GITHUB_REPOSITORY": self.repo_name,
            "GITHUB_ACTOR": "alice",
            "GITHUB_ACTOR_ID": "9001",
            "GITHUB_TRIGGERING_ACTOR": "alice",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_TOKEN": "gh-token-secret",
            "ORG_MEMBERS_TOKEN": "org-secret",
            "PR_NUMBER": "42",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(jobs.reliability, "github_client",
                         side_effect=lambda auth, url, **kw: NS(get_repo=lambda n: self.repo, requester=requester)),
            self.assertRaises(Exception),
        ):
            jobs.check_reply_actor()


class CallerGatingAndQueueTests(unittest.TestCase):
    """Verify actual caller YAML gating, permissions, source resolution, and shared PR mutex."""

    def setUp(self):
        self.caller = _load_yaml(CALLER_PATH)
        self.example = _load_yaml(EXAMPLE_PATH)
        self.reusable = _load_yaml(REUSABLE_PATH)

    def _github_ctx(self, *, event_name="issue_comment", body="/ask Hi", actor="alice",
                    actor_id="9001", association="NONE", pr_number=42, run_id="777",
                    is_pr=True, cancelled=False, admit_result="success", admit_output="true",
                    ack_result="skipped", inputs=None):
        comment = {
            "body": body,
            "author_association": association,
            "user": {"login": actor, "id": int(actor_id), "type": "User"},
        }
        event = {"action": "created", "comment": comment}
        if event_name == "issue_comment":
            event["issue"] = {"number": pr_number, **({"pull_request": {"url": "x"}} if is_pr else {})}
        else:
            event["pull_request"] = {"number": pr_number}
        return {
            "_cancelled": cancelled,
            "inputs": inputs or {"progress_only": False, "progress_cancelled": False},
            "github": {
                "repository": "pipelab-org/pipelock",
                "event_name": event_name,
                "run_attempt": "1",
                "run_id": run_id,
                "actor": actor,
                "actor_id": str(actor_id),
                "triggering_actor": actor,
                "event": event,
            },
            "needs": {
                "acknowledge": {"result": ack_result, "outputs": {}},
                "admit-reply": {"result": admit_result, "outputs": {"admitted": admit_output}},
            },
        }

    def test_admit_reply_job_gates_review_and_never_invokes_mutex_on_denial_or_bad_output(self):
        for label, workflow in (("local", self.caller), ("example", self.example)):
            with self.subTest(caller=label):
                self.assertIn("admit-reply", workflow["jobs"])
                review_job = workflow["jobs"]["review"]
                self.assertEqual(["acknowledge", "admit-reply"], review_job["needs"])
                review_if = review_job["if"]
                admit_if = workflow["jobs"]["admit-reply"]["if"]

                # Admitted concealed member enters review (and thus shared per-PR mutex).
                for event_name, body, association in (
                    ("issue_comment", "/ask Question", "NONE"),
                    ("issue_comment", "/ask Question", "CONTRIBUTOR"),
                    ("issue_comment", "/ask Question", "MEMBER"),
                    ("pull_request_review_comment", "/ask Line question", "NONE"),
                    ("pull_request_review_comment", "/resolve", "CONTRIBUTOR"),
                ):
                    ctx = self._github_ctx(event_name=event_name, body=body, association=association,
                                           admit_result="success", admit_output="true")
                    self.assertTrue(_eval_gh_expr(admit_if, ctx))
                    self.assertTrue(_eval_gh_expr(review_if, ctx))

                # Denial, cancellation, skipped, or missing/malformed outputs NEVER invoke review.
                for admit_result, admit_output, cancelled in (
                    ("failure", "", False),
                    ("failure", "true", False),
                    ("cancelled", "", True),
                    ("cancelled", "true", False),
                    ("skipped", "", False),
                    ("skipped", "true", False),
                    ("success", "", False),
                    ("success", "false", False),
                    ("success", "yes", False),
                    ("success", "1", False),
                    ("success", "true ", False),
                ):
                    ctx = self._github_ctx(admit_result=admit_result, admit_output=admit_output,
                                           cancelled=cancelled)
                    self.assertFalse(
                        _eval_gh_expr(review_if, ctx),
                        f"review must not run for result={admit_result!r}, output={admit_output!r}, cancelled={cancelled}",
                    )

    def test_all_valid_replies_and_reviews_share_the_exact_same_per_pr_mutex(self):
        expected_group = "agent-review-pipelab-org/pipelock-42"
        self.assertEqual("false", self.reusable["concurrency"]["cancel-in-progress"])
        cases = [
            # Maintainer /review
            self._github_ctx(event_name="issue_comment", body="/review", actor="luckyPipewrench",
                             actor_id="142104046", association="MEMBER"),
            # Admitted member with MEMBER, NONE, CONTRIBUTOR associations
            self._github_ctx(event_name="issue_comment", body="/ask Q", association="MEMBER"),
            self._github_ctx(event_name="issue_comment", body="/ask Q", association="NONE"),
            self._github_ctx(event_name="pull_request_review_comment", body="/ask Q", association="CONTRIBUTOR"),
            self._github_ctx(event_name="pull_request_review_comment", body="/resolve", association="NONE"),
            # Josh exception with OWNER and NONE
            self._github_ctx(event_name="issue_comment", body="/ask Q", actor="luckyPipewrench",
                             actor_id="142104046", association="OWNER"),
            self._github_ctx(event_name="pull_request_review_comment", body="/resolve", actor="luckyPipewrench",
                             actor_id="142104046", association="NONE"),
        ]
        for ctx in cases:
            self.assertEqual(expected_group, _eval_concurrency_group(self.reusable, ctx))

        # Progress-only stays outside the per-PR mutex.
        progress_ctx = self._github_ctx(
            event_name="issue_comment", body="/review", actor="luckyPipewrench",
            actor_id="142104046", association="MEMBER",
            inputs={"progress_only": True, "progress_cancelled": False},
        )
        self.assertEqual("agent-review-pipelab-org/pipelock-progress-777",
                         _eval_concurrency_group(self.reusable, progress_ctx))

    def test_review_progress_and_cancelled_paths_remain_intact(self):
        jobs_map = self.caller["jobs"]
        # /review skips admit-reply, runs acknowledge, and runs review even if acknowledge fails.
        for ack_result in ("success", "failure"):
            ctx = self._github_ctx(
                event_name="issue_comment", body="/review", actor="luckyPipewrench",
                actor_id="142104046", association="MEMBER",
                ack_result=ack_result, admit_result="skipped", admit_output="",
            )
            self.assertTrue(_eval_gh_expr(jobs_map["acknowledge"]["if"], ctx))
            self.assertFalse(_eval_gh_expr(jobs_map["admit-reply"]["if"], ctx))
            self.assertTrue(_eval_gh_expr(jobs_map["review"]["if"], ctx))
            self.assertFalse(_eval_gh_expr(jobs_map["cancelled"]["if"], ctx))

        # Cancelled /review runs cancelled job and skips admit-reply and review.
        cancelled_ctx = self._github_ctx(
            event_name="issue_comment", body="/review", actor="luckyPipewrench",
            actor_id="142104046", association="MEMBER", cancelled=True,
            ack_result="success", admit_result="skipped", admit_output="",
        )
        self.assertFalse(_eval_gh_expr(jobs_map["admit-reply"]["if"], cancelled_ctx))
        self.assertFalse(_eval_gh_expr(jobs_map["review"]["if"], cancelled_ctx))
        self.assertTrue(_eval_gh_expr(jobs_map["cancelled"]["if"], cancelled_ctx))

    def test_admit_reply_is_read_only_secret_minimal_and_never_checks_out_pr_head(self):
        admit = self.caller["jobs"]["admit-reply"]
        self.assertEqual({"contents": "read", "pull-requests": "read"}, admit["permissions"])
        serialized = json.dumps(admit)
        for forbidden in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_API_KEY_2",
            "OPENAI_API_KEY",
            "AGENT_REVIEW_LEARNINGS_APP_ID",
            "AGENT_REVIEW_LEARNINGS_APP_KEY",
            "pull_request.head.sha",
        ):
            self.assertNotIn(forbidden, serialized)
        # github.workflow_sha is an input for issue_comment. Checkout stays on the
        # validated output, including for pull_request_review_comment merge SHAs.
        self.assertIn("github.workflow_sha", serialized)
        self.assertNotIn("ref: ${{ github.workflow_sha }}", serialized)
        self.assertNotIn("ref: ${{ github.sha }}", serialized)
        self.assertNotIn("ref: ${{ github.event.pull_request.head.sha }}", serialized)
        self.assertIn("ORG_MEMBERS_TOKEN", serialized)

        checkout = next(s for s in admit["steps"] if s.get("uses", "").startswith("actions/checkout@"))
        self.assertEqual("pipelab-org/agent-review", checkout["with"]["repository"])
        self.assertEqual("${{ steps.reply-source.outputs.reviewer_sha }}", checkout["with"]["ref"])
        self.assertEqual("false", checkout["with"]["persist-credentials"])

    def test_admit_reply_source_step_resolves_pinned_or_default_branch_and_fails_closed(self):
        step = self.caller["jobs"]["admit-reply"]["steps"][0]
        self.assertEqual("reply-source", step["id"])
        script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]

        class _Body(io.BytesIO):
            def __init__(self, payload, url):
                super().__init__(json.dumps(payload).encode())
                self.url = url

            def geturl(self):
                return self.url

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def run_script(repository: str, reviewer_call: str, responses=(), *, event="issue_comment",
                       loaded=SHA, workflow="e" * 40, final_urls=None):
            calls = []

            class _Opener:
                def open(self, req, timeout=None):
                    if timeout != 30:
                        raise AssertionError(timeout)
                    calls.append(req.full_url)
                    value = responses[len(calls) - 1]
                    if isinstance(value, Exception):
                        raise value
                    final = req.full_url if final_urls is None else final_urls[len(calls) - 1]
                    return _Body(value, final)

            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "out"
                env = {
                    "GITHUB_REPOSITORY": repository,
                    "GITHUB_TOKEN": "fixture-token",
                    "GITHUB_EVENT_NAME": event,
                    "GITHUB_SHA": loaded,
                    "GITHUB_WORKFLOW_SHA": workflow,
                    "REVIEWER_CALL": reviewer_call,
                    "GITHUB_OUTPUT": str(out),
                }
                with (
                    patch.dict(os.environ, env, clear=True),
                    patch("urllib.request.build_opener", return_value=_Opener()),
                ):
                    try:
                        exec(compile(script, "<caller-reply-source>", "exec"), {})
                    except SystemExit as err:
                        return str(err), out.read_text() if out.exists() else "", calls
                return None, out.read_text() if out.exists() else "", calls

        # issue_comment executes the workflow-file commit, not the distinct event SHA.
        err, out, calls = run_script(
            "pipelab-org/agent-review",
            contract.LOCAL_CALL,
            [{"default_branch": "main"}, {"sha": "d" * 40}],
            event="issue_comment",
            loaded="1" * 40,
            workflow=SHA,
        )
        self.assertIsNone(err)
        self.assertEqual(f"reviewer_sha={SHA}\n", out)
        self.assertNotIn("1" * 40, out)
        self.assertEqual([], calls)

        # Review comments must not execute the event SHA or the merge workflow SHA.
        err, out, calls = run_script(
            "pipelab-org/agent-review",
            contract.LOCAL_CALL,
            [{"default_branch": "main"}, {"sha": "d" * 40}],
            event="pull_request_review_comment",
            loaded="1" * 40,
            workflow="2" * 40,
        )
        self.assertIsNone(err)
        self.assertEqual(f"reviewer_sha={'d' * 40}\n", out)
        self.assertEqual([
            "https://api.github.com/repos/pipelab-org/agent-review",
            "https://api.github.com/repos/pipelab-org/agent-review/commits/main",
        ], calls)

        # A redirect that reports a different final URL cannot choose the checkout.
        err, out, calls = run_script(
            "pipelab-org/agent-review",
            contract.LOCAL_CALL,
            [{"default_branch": "main"}, {"sha": "d" * 40}],
            event="pull_request_review_comment",
            final_urls=[
                "https://api.github.com/repos/pipelab-org/agent-review",
                "https://evil.example/steal",
            ],
        )
        self.assertEqual("Trusted reply source unavailable; no repository code executed", err)
        self.assertEqual("", out)

        # Remote caller extracts exact pinned SHA without any API call.
        err, out, calls = run_script("pipelab-org/pipelock", contract.REMOTE_CALL + SHA)
        self.assertIsNone(err)
        self.assertEqual(f"reviewer_sha={SHA}\n", out)
        self.assertEqual([], calls)

        # Local caller in non-engine repo, unknown event, or malformed ref fails closed.
        for repo, call, responses, event, loaded, workflow in (
            ("pipelab-org/pipelock", contract.LOCAL_CALL, [], "issue_comment", SHA, SHA),
            ("pipelab-org/pipelock", contract.REMOTE_CALL + "main", [], "issue_comment", SHA, SHA),
            ("pipelab-org/pipelock", "evil/agent-review/.github/workflows/agent-review-reusable.yaml@" + SHA, [], "issue_comment", SHA, SHA),
            ("pipelab-org/agent-review", contract.LOCAL_CALL, [], "push", SHA, SHA),
            ("pipelab-org/agent-review", contract.LOCAL_CALL, [], "issue_comment", "1" * 40, "main"),
            ("pipelab-org/agent-review", contract.LOCAL_CALL, [RuntimeError("boom")], "pull_request_review_comment", "1" * 40, "2" * 40),
            ("pipelab-org/agent-review", contract.LOCAL_CALL, [{"default_branch": "main"}, {"sha": "not-a-sha"}], "pull_request_review_comment", "1" * 40, "2" * 40),
        ):
            with self.subTest(repo=repo, call=call, event=event, loaded=loaded, workflow=workflow):
                err, out, _ = run_script(repo, call, responses, event=event, loaded=loaded, workflow=workflow)
                self.assertEqual("Trusted reply source unavailable; no repository code executed", err)
                self.assertEqual("", out)


    def test_review_comment_redirect_does_not_forward_the_token_or_select_a_sha(self):
        """The production opener must fail closed. A mock of build_opener cannot show that."""
        step = self.caller["jobs"]["admit-reply"]["steps"][0]
        script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        hits = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                hits.append((self.path, self.headers.get("Authorization"), self.server.server_address[1]))
                if self.path.startswith("/repos/"):
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{steal.server_address[1]}/steal")
                    self.end_headers()
                    return
                body = json.dumps({"sha": "d" * 40}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        steal = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        origin = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threads = [threading.Thread(target=steal.serve_forever, daemon=True),
                   threading.Thread(target=origin.serve_forever, daemon=True)]
        for thread in threads:
            thread.start()

        def stop():
            steal.shutdown()
            origin.shutdown()
            steal.server_close()
            origin.server_close()

        self.addCleanup(stop)
        root = f"http://127.0.0.1:{origin.server_address[1]}/repos/pipelab-org/agent-review"
        executed = script.replace("https://api.github.com/repos/pipelab-org/agent-review", root, 1)
        self.assertNotIn("https://api.github.com/repos/pipelab-org/agent-review", executed.split("def read", 1)[0])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            env = {
                "GITHUB_REPOSITORY": "pipelab-org/agent-review",
                "GITHUB_TOKEN": "fixture-token",
                "GITHUB_EVENT_NAME": "pull_request_review_comment",
                "GITHUB_SHA": "1" * 40,
                "GITHUB_WORKFLOW_SHA": "2" * 40,
                "REVIEWER_CALL": contract.LOCAL_CALL,
                "GITHUB_OUTPUT": str(out),
            }
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(SystemExit) as raised:
                    exec(compile(executed, "<caller-reply-source-redirect>", "exec"), {})
        self.assertEqual("Trusted reply source unavailable; no repository code executed", str(raised.exception))
        self.assertFalse(out.exists())
        self.assertEqual([("/repos/pipelab-org/agent-review", "Bearer fixture-token", origin.server_address[1])], hits)

    def _api_pair(self, mode):
        hits = []

        class Handler(BaseHTTPRequestHandler):
            def _record(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                hits.append((self.server.server_address[1], self.command, self.path,
                             self.headers.get("Authorization")))

            def do_GET(self):
                self._respond()

            def do_POST(self):
                self._respond()

            def do_PATCH(self):
                self._respond()

            def _respond(self):
                self._record()
                if self.server is origin and mode == "redirect":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{steal.server_address[1]}/steal")
                    self.end_headers()
                    return
                if self.path == "/steal" or self.path.endswith("/commits/main"):
                    payload = {"sha": "d" * 40, "default_branch": "main"}
                elif self.path.rstrip("/").endswith("/pipelab-org/agent-review"):
                    payload = {"default_branch": "main"}
                else:
                    payload = {"state": "open", "id": 9,
                               "head": {"repo": {"full_name": "example/project", "fork": False}, "sha": "a" * 40},
                               "base": {"repo": {"full_name": "example/project"}, "sha": "b" * 40},
                               "user": followups.JOSH, "body": "/review",
                               "created_at": "2026-10-28T00:00:00Z", "updated_at": "2026-10-28T00:00:00Z"}
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        steal = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        origin = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        for server in (steal, origin):
            threading.Thread(target=server.serve_forever, daemon=True).start()

        def stop():
            steal.shutdown()
            origin.shutdown()
            steal.server_close()
            origin.server_close()

        self.addCleanup(stop)
        return origin, steal, hits

    def _inline(self, job):
        step = self.reusable["jobs"][job]["steps"][0]
        return step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]

    def _exec_inline(self, script, env):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            outcome = Path(td) / "outcome.json"
            env = dict(env)
            env.setdefault("GITHUB_OUTPUT", str(out))
            env.setdefault("REVIEW_OUTCOME_PATH", str(outcome))
            with patch.dict(os.environ, env, clear=True):
                try:
                    exec(compile(script, "<reusable-inline>", "exec"), {})
                except SystemExit as err:
                    text = out.read_text() if out.exists() else ""
                    recorded = outcome.read_text() if outcome.exists() else ""
                    return str(err), text, recorded
            text = out.read_text() if out.exists() else ""
            recorded = outcome.read_text() if outcome.exists() else ""
            return None, text, recorded

    def test_direct_reply_source_response_publishes_only_the_api_sha(self):
        origin, steal, hits = self._api_pair("direct")
        root = f"http://127.0.0.1:{origin.server_address[1]}/repos/pipelab-org/agent-review"
        for job in ("reply", "publish-reply"):
            with self.subTest(job=job):
                hits.clear()
                script = self._inline(job).replace(
                    "https://api.github.com/repos/pipelab-org/agent-review", root, 1)
                err, out, _ = self._exec_inline(script, {
                    "GITHUB_REPOSITORY": "pipelab-org/agent-review",
                    "GITHUB_TOKEN": "fixture-token",
                    "LOADED_REVIEW_SOURCE_SHA": "1" * 40,
                })
                self.assertIsNone(err)
                self.assertEqual(f"reviewer_sha={'d' * 40}\n", out)
                self.assertNotIn("1" * 40, out)
                self.assertEqual([], [hit for hit in hits if hit[0] == steal.server_address[1]])
                self.assertTrue(hits)
                self.assertTrue(all(hit[3] == "Bearer fixture-token" for hit in hits))

    def test_redirected_workflow_api_requests_publish_nothing_and_drop_the_token(self):
        cases = (
            ("reply", "https://api.github.com/repos/pipelab-org/agent-review", {
                "GITHUB_REPOSITORY": "pipelab-org/agent-review",
                "GITHUB_TOKEN": "fixture-token",
                "LOADED_REVIEW_SOURCE_SHA": "1" * 40,
            }, "Trusted reply source unavailable; no repository code executed"),
            ("publish-reply", "https://api.github.com/repos/pipelab-org/agent-review", {
                "GITHUB_REPOSITORY": "pipelab-org/agent-review",
                "GITHUB_TOKEN": "fixture-token",
                "LOADED_REVIEW_SOURCE_SHA": "1" * 40,
            }, "Trusted reply source unavailable; no repository code executed"),
            ("progress", "https://api.github.com/", {
                "GH_TOKEN": "fixture-token",
                "GITHUB_EVENT_NAME": "issue_comment",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_ACTOR": followups.JOSH["login"],
                "GITHUB_TRIGGERING_ACTOR": followups.JOSH["login"],
                "GITHUB_ACTOR_ID": str(followups.JOSH["id"]),
                "GITHUB_REPOSITORY": "example/project",
                "GITHUB_RUN_ID": "123",
                "PROGRESS_ONLY": "true",
            }, "Review progress update unavailable; inspect the Actions run"),
            ("notify-failure", "https://api.github.com/", {
                "GH_TOKEN": "fixture-token",
                "GITHUB_EVENT_NAME": "issue_comment",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_ACTOR": followups.JOSH["login"],
                "GITHUB_TRIGGERING_ACTOR": followups.JOSH["login"],
                "GITHUB_ACTOR_ID": str(followups.JOSH["id"]),
                "GITHUB_REPOSITORY": "example/project",
                "GITHUB_RUN_ID": "123",
                "ADMISSION_RESULT": "success",
                "LEARNINGS_REVOKE_FAILED": "false",
                "REVIEW_HEAD": "a" * 40,
                "REVIEW_BASE": "b" * 40,
            }, "Review failure notification failed; inspect Actions status"),
        )
        event = {"action": "created", "repository": {"full_name": "example/project"},
                 "issue": {"number": 1, "pull_request": {"url": "x"}},
                 "comment": {"id": 9, "body": "/review", "user": followups.JOSH,
                             "author_association": "MEMBER",
                             "created_at": "2026-10-28T00:00:00Z",
                             "updated_at": "2026-10-28T00:00:00Z"}}
        for job, needle, env, message in cases:
            with self.subTest(job=job):
                origin, steal, hits = self._api_pair("redirect")
                script = self._inline(job).replace(needle, f"http://127.0.0.1:{origin.server_address[1]}/"
                                                     + ("repos/pipelab-org/agent-review" if needle.endswith("agent-review") else ""), 1)
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "event.json"
                    path.write_text(json.dumps(event))
                    err, out, recorded = self._exec_inline(script, dict(env, GITHUB_EVENT_PATH=str(path)))
                self.assertEqual(message, err)
                self.assertNotIn("d" * 40, out)
                self.assertNotIn("fixture-token", out + recorded)
                steal_hits = [hit for hit in hits if hit[0] == steal.server_address[1]]
                self.assertEqual([], steal_hits)
                self.assertTrue(any(hit[3] == "Bearer fixture-token" for hit in hits))
                self.assertFalse(any(hit[1] in {"POST", "PATCH"} and hit[0] == steal.server_address[1] for hit in hits))


if __name__ == "__main__":
    unittest.main()
