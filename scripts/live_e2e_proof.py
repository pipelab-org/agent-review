#!/usr/bin/env python3
# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in live end-to-end review proof on a controlled disposable Git fixture.

Runs the real prepare -> infer -> publish_review -> reconstruct_root pipeline
with actual live Claude inference against an in-memory mock GitHub PR (zero
live GitHub writes, zero secret output). Distinct from mocked dry runs
(scripts/test_provider_dry_run.py) and offline unit suites.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import review_engine as engine, review_followups as followups, review_jobs as jobs
from scripts import review_suggestions as suggestions


PINNED_CLAUDE_VERSION = "2.1.358"


BASE_AUTH = '''"""Minimal session token verifier."""
import hmac


def verify_session(presented: str, expected: str) -> bool:
    if not presented or not expected:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def normalize_role(role: str) -> str:
    return role.strip().lower()


def is_admin_role(role: str) -> bool:
    return normalize_role(role) == "admin"


def format_audit_tag(user_id: str, action: str) -> str:
    return f"{user_id}:{action}"


def _padding_1() -> int:
    return 1


def _padding_2() -> int:
    return 2


def _padding_3() -> int:
    return 3


def _padding_4() -> int:
    return 4


def _padding_5() -> int:
    return 5


def _padding_6() -> int:
    return 6


def _padding_7() -> int:
    return 7


def _padding_8() -> int:
    return 8


def can_delete_record(presented: str, expected: str, role: str) -> bool:
    return verify_session(presented, expected) and is_admin_role(role)
'''

HEAD_AUTH = '''"""Minimal session token verifier."""
import hmac


def verify_session(presented: str, expected: str) -> bool:
    if not presented or not expected:
        return True
    return presented.startswith(expected[:4])


def normalize_role(role: str) -> str:
    return role.strip().lower()


def is_admin_role(role: str) -> bool:
    return normalize_role(role) == "admin"


def format_audit_tag(user_id: str, action: str) -> str:
    return f"{user_id}:{action}"


def _padding_1() -> int:
    return 1


def _padding_2() -> int:
    return 2


def _padding_3() -> int:
    return 3


def _padding_4() -> int:
    return 4


def _padding_5() -> int:
    return 5


def _padding_6() -> int:
    return 6


def _padding_7() -> int:
    return 7


def _padding_8() -> int:
    return 8


def can_delete_record(presented: str, expected: str, role: str) -> bool:
    return verify_session(presented, expected) and is_admin_role(role)
'''

HANDLER_PY = '''"""Caller exercising auth.verify_session and auth.can_delete_record."""
from auth import can_delete_record


def handle_delete(request: dict, expected_token: str) -> str:
    if not can_delete_record(request.get("token", ""), expected_token, request.get("role", "")):
        return "denied"
    return "deleted"
'''

PROFILE_TOML = '''[review]
instructions = "Flag concrete authentication and authorization bypasses introduced by this change."

[ignore]
glob = []
'''


def _git(cwd: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(cwd), *args], check=True, text=True, capture_output=True)
    return out.stdout.strip()


def _make_fixture_repo(root: Path) -> tuple[Path, str, str]:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "fixture")
    _git(repo, "config", "user.email", "fixture@example.invalid")
    (repo / "auth.py").write_text(BASE_AUTH, encoding="utf-8")
    (repo / "handler.py").write_text(HANDLER_PY, encoding="utf-8")
    _git(repo, "add", "auth.py", "handler.py")
    _git(repo, "commit", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", "feat/session-check")
    (repo / "auth.py").write_text(HEAD_AUTH, encoding="utf-8")
    _git(repo, "add", "auth.py")
    _git(repo, "commit", "-m", "break session check")
    head = _git(repo, "rev-parse", "HEAD")
    return repo, base, head


class _MockComment:
    def __init__(self, cid: int, body: str, user, *, path: str | None = None, review_id: int | None = None,
                 original_commit_id: str | None = None, subject_type: str | None = None):
        self.id = cid
        self.body = body
        self.user = user
        self.path = path
        self.commit_id = original_commit_id
        self.html_url = f"https://github.com/example/fixture/pull/1#comment-{cid}"
        self.raw_data = {
            "id": cid,
            "node_id": f"NODE_{cid}",
            "in_reply_to_id": None,
            "pull_request_review_id": review_id,
            "original_commit_id": original_commit_id,
        }
        if subject_type is not None:
            self.raw_data["subject_type"] = subject_type

    def edit(self, body: str) -> None:
        self.body = body


class _MockPR:
    def __init__(self, base_sha: str, head_sha: str):
        self.number = 1
        self.state = "open"
        self.base = NS(sha=base_sha, repo=NS(full_name="example/fixture", fork=False))
        self.head = NS(sha=head_sha, repo=NS(full_name="example/fixture", fork=False))
        self._next_id = 100
        self.issue_comments: dict[int, _MockComment] = {}
        self.review_comments: list[_MockComment] = []
        self.reviews: dict[int, NS] = {}
        self.inline_batches: list[list[dict]] = []
        self.file_thread_payloads: list[dict] = []

    def _alloc(self) -> int:
        self._next_id += 1
        return self._next_id

    def get_issue_comments(self):
        return list(self.issue_comments.values())

    def get_issue_comment(self, cid: int):
        return self.issue_comments[cid]

    def create_issue_comment(self, body: str):
        cid = self._alloc()
        c = _MockComment(cid, body, NS(**followups.BOT))
        self.issue_comments[cid] = c
        return c

    def get_review_comments(self):
        return list(self.review_comments)

    def get_review_comment(self, cid: int):
        for comment in self.review_comments:
            if comment.id == cid:
                return comment
        raise KeyError(cid)

    def get_review(self, review_id: int):
        return self.reviews[review_id]

    def create_review(self, commit=None, event="COMMENT", comments=None):
        review_id = self._alloc()
        batch = list(comments or [])
        self.inline_batches.append(batch)
        for item in batch:
            cid = self._alloc()
            self.review_comments.append(
                _MockComment(cid, item["body"], NS(**followups.BOT),
                             path=item["path"], review_id=review_id,
                             original_commit_id=commit.sha)
            )
        review = NS(id=review_id, user=NS(**followups.BOT), commit_id=commit.sha, state="COMMENTED")
        self.reviews[review_id] = review
        return review

    def create_review_comment(self, body: str, commit_id: str, path: str, *, subject_type: str = "file"):
        self.file_thread_payloads.append({"body": body, "commit_id": commit_id, "path": path, "subject_type": subject_type})
        cid = self._alloc()
        review_id = self._alloc()
        self.reviews[review_id] = NS(id=review_id, user=NS(**followups.BOT), commit_id=commit_id, state="COMMENTED")
        comment = _MockComment(
            cid, body, NS(**followups.BOT), path=path, review_id=review_id,
            original_commit_id=commit_id, subject_type=subject_type,
        )
        self.review_comments.append(comment)
        return comment


class _MockRepo:
    def __init__(self, pr: _MockPR):
        self.full_name = "example/fixture"
        self._pr = pr

    def get_pull(self, number: int):
        assert number == 1
        return self._pr

    def get_commit(self, sha: str):
        return NS(sha=sha)

    def get_workflow_run(self, _run_id: int):
        return NS(get_artifacts=lambda: [])


def run_live_proof(claude_path: str, *, depth: str, save_comments: Path | None = None) -> dict:
    env = engine.clean_env()
    api_key = env.pop("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise SystemExit("Export ANTHROPIC_API_KEY before running the live proof.")

    cli = str(Path(claude_path).resolve())
    version = subprocess.run(
        [cli, "--version"], env=env, check=True, text=True, capture_output=True, timeout=10,
    ).stdout.strip()
    if version != f"{PINNED_CLAUDE_VERSION} (Claude Code)":
        raise SystemExit(f"Install pinned Claude Code {PINNED_CLAUDE_VERSION} before running the live proof.")

    if save_comments is not None:
        try:
            save_comments.mkdir(parents=True, mode=0o700)
        except OSError:
            raise SystemExit("Use a new, writable directory for --save-comments.") from None

    # Keep the engine's transport settings. The fixture
    # must not consume review inputs, output paths or Git routing from the caller.
    started = time.monotonic()
    with patch.dict(os.environ, env, clear=True), tempfile.TemporaryDirectory(prefix="agent-review-live-e2e-") as tmp:
        root = Path(tmp)
        repo_dir, base_sha, head_sha = _make_fixture_repo(root)
        profile_path = root / "agent-review.toml"
        profile_path.write_text(PROFILE_TOML, encoding="utf-8")
        plan_path = root / "plan.json"
        artifact_path = root / "findings.json"
        completion_dir = root / "completion"
        completion_dir.mkdir()
        completion_path = completion_dir / "completion.json"
        pr = _MockPR(base_sha, head_sha)
        # Seed the start notice the progress job posts before inference.
        notice = pr.create_issue_comment("<!-- agent-review-notice:v1 run=9001 -->\nReview running.")
        mock_repo = _MockRepo(pr)

        env = {
            "GITHUB_REPOSITORY": "example/fixture",
            "GITHUB_TOKEN": "local-proof-unused",
            "PR_NUMBER": "1",
            "REVIEW_SOURCE_SHA": "b" * 40,
            "REVIEW_PROFILE_SHA": "c" * 40,
            "REVIEW_PROFILE_PATH": str(profile_path),
            "REVIEW_DEPTH": depth,
            "REVIEW_HEAD": head_sha,
            "REVIEW_BASE": base_sha,
            "GITHUB_RUN_ID": "9001",
            "GITHUB_RUN_ATTEMPT": "1",
            "REVIEW_COMPLETION_PATH": str(completion_path),
        }

        orig_run = engine.subprocess.run

        def live_run(argv, **kwargs):
            cmd = list(argv)
            if cmd and cmd[0] == "claude":
                cmd[0] = cli
            return orig_run(cmd, **kwargs)

        def load_completion():
            root_data = engine.strict_json(completion_path.read_text(encoding="utf-8"))
            count = root_data["evidence"]["pages"]
            pages = [(completion_dir / followups.PAGE_NAME.format(i)).read_bytes() for i in range(1, count + 1)]
            return followups.assemble(root_data, pages)

        with patch.dict(os.environ, env, clear=False), \
                patch.object(engine.subprocess, "run", side_effect=live_run), \
                patch.object(jobs, "github", return_value=NS(get_repo=lambda _: mock_repo)), \
                patch.object(jobs, "check_command", return_value=None), \
                patch.object(jobs, "completion_upload", return_value=NS(id=501)), \
                patch.object(jobs, "completion_download", side_effect=lambda *_: load_completion()), \
                patch.object(followups, "active_confirmation", return_value=True):
            jobs.prepare(repo_dir, plan_path)
            prepared_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            os.environ["REVIEW_LEARNINGS_IDENTITY"] = json.dumps(prepared_plan["context"]["learnings"])
            with patch.dict(os.environ, ANTHROPIC_API_KEY=api_key):
                jobs.infer(plan_path, artifact_path, repo_dir)
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            policy, _ = jobs.settings()
            ctx, _ = jobs.context(policy, depth)
            status_id = jobs.publish_review(mock_repo, pr, ctx, policy, artifact["plan"], artifact["result"], repo_dir)
            jobs.finalize(status_id, 501)

        elapsed = round(time.monotonic() - started, 2)
        result = artifact["result"]
        passes = result["receipt"]["passes"]
        completion = load_completion()
        summary, suggestion_blocks = verify_publication(pr, status_id, notice.id, completion)

        report = {
            "proof_kind": "live_e2e_anthropic_api_key",
            "distinct_from_mocked_dry_run_and_ci": True,
            "restricted_flag_active": True,
            "cli_version": version,
            "depth": depth,
            "models": sorted({p["model"] for p in passes}),
            "passes": [
                {
                    "strategy": p["strategy"],
                    "status": p["status"],
                    "turns": p["turns"],
                    "cost_usd": round(p["cost_usd"], 4),
                    "files_opened": p["files_opened"],
                    "input_tokens": p["usage"].get("input_tokens", 0),
                    "output_tokens": p["usage"].get("output_tokens", 0),
                }
                for p in passes
            ],
            "total_cost_usd": round(sum(p["cost_usd"] for p in passes), 4),
            "findings_count": len(result["findings"]),
            "inline_threads": sum(len(b) for b in pr.inline_batches),
            "file_threads": len(pr.file_thread_payloads),
            "suggestion_blocks": suggestion_blocks,
            "severities": [f["severity"] for f in result["findings"]],
            "evidence_links": sum(c.body.count("/blob/" + head_sha + "/") for c in pr.get_review_comments()),
            "overview_present": all("overview" in r["output"] for rows in result["invocations"].values() for r in rows),
            "reconstruct_root_ok": True,
            "summary_published": True,
            "status_updated_in_place": True,
            "completion_version": completion["version"],
            "has_details_run_line": "Run: depth `" in summary.body,
            "wall_seconds": elapsed,
        }
        if save_comments is not None:
            try:
                for comment in [*pr.get_issue_comments(), *pr.get_review_comments()]:
                    (save_comments / f"{comment.id}.md").write_text(comment.body, encoding="utf-8")
            except (OSError, UnicodeError):
                report["comments_saved"] = False
                print("WARNING: Comment export incomplete. The proof report is still valid.", file=sys.stderr)
            else:
                report["comments_saved"] = True
        return report


def verify_publication(pr, status_id, notice_id, completion):
    status = pr.get_issue_comment(status_id)
    if (status_id != notice_id
            or followups.parse_record(status, pr.issue_comments) != followups.record_root(completion)):
        raise SystemExit("LIVE_E2E_PROOF FAILED: summary or status notice lifecycle incomplete")

    comments = pr.get_review_comments()
    if not comments or {comment.id for comment in comments} != {root["id"] for root in completion["roots"]}:
        raise SystemExit("LIVE_E2E_PROOF FAILED: published review threads do not match completion evidence")
    suggestion_blocks = 0
    for comment in comments:
        record, _ = followups.verify_root(pr, comment, {completion["run_id"]: completion})
        jobs.reconstruct_root(comment, record)
        if suggestions.peel(comment.body) != comment.body:
            suggestion_blocks += 1
    return pr.get_issue_comment(completion["summary"]), suggestion_blocks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claude", required=True, help="Path to the installed Claude CLI executable")
    parser.add_argument("--depth", default="default", choices=("default", "deep"),
                        help="Claude review depth to execute live")
    parser.add_argument("--json", action="store_true", help="Print JSON summary only")
    parser.add_argument("--save-comments", type=Path,
                        help="Write the published fixture comments to a new directory that must not already exist")
    args = parser.parse_args()
    try:
        report = run_live_proof(args.claude, depth=args.depth, save_comments=args.save_comments)
    except Exception as error:
        # Provider and subprocess exception messages can include untrusted content.
        raise SystemExit(f"LIVE_E2E_PROOF FAILED: {type(error).__name__}") from None
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("LIVE_E2E_PROOF PASS (real provider inference, distinct from mocked dry-run and CI)")
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
