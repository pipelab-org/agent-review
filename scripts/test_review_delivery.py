# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline fresh-process tests of the ordinary finalize CLI."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import zipfile

from scripts import test_review_jobs as fixtures
from scripts import review_followups as f, review_jobs as j
from scripts.test_review_followups import run_data


def offline(state):
    """Only the GitHub transport and the clock are simulated."""
    import requests
    env = state["env"]
    pr = fixtures.Pull(env["GITHUB_REPOSITORY"], state["head"], env["REVIEW_BASE"])
    pr.number = int(env["PR_NUMBER"])
    for row in state["comments"]:
        pr.comments[row["id"]] = fixtures.Comment(row["id"], row["body"], NS(**row["user"]), row)
    status = pr.comments[int(env["REVIEW_STATUS_ID"])]
    edits = []
    # Each read returns a new comment object, as a later GitHub GET does.
    # Mutating one snapshot must not change the body a subsequent read returns.
    live = {comment.id: comment.body for comment in pr.comments.values()}
    original_get = pr.get_issue_comment

    def edit(body):
        edits.append(body)
        live[status.id] = body
        status.body = body
        if state.get("lost"):
            raise TimeoutError

    def get_issue_comment(comment_id):
        comment = original_get(comment_id)
        snapshot = fixtures.Comment(comment_id, live[comment_id], comment.user,
                                    dict(comment.raw_data, body=live[comment_id]))
        if comment_id == status.id:
            snapshot.edit = edit
        return snapshot

    pr.get_issue_comment = get_issue_comment
    checks = []
    original_check_pr = j.check_pr

    def check_pr(repo, ctx):
        result = original_check_pr(repo, ctx)
        checks.append(1)
        return result

    def pushing_read(comment_id):
        # A push becomes visible while confirmation re-reads its comments.
        if state.get("during") == "push" and len(checks) >= state["push_after"]:
            pr.head.sha = "f" * 40
        return get_issue_comment(comment_id)

    pr.get_issue_comment = pushing_read
    blob = Path(state["archive"]).read_bytes()
    upload = NS(id=state["upload"], name="agent-review-completion", expired=False,
                digest=state["digest"], archive_download_url="https://api.github.com/repos/" +
                env["GITHUB_REPOSITORY"] + "/actions/artifacts/" + str(state["upload"]) + "/zip")
    run = fixtures.artifact_run(upload, raw_data=state["run"])
    pages = [fixtures.artifact_page()] * state.get("absent", 0) + [fixtures.artifact_page(upload)]
    run.requester.requestJsonAndCheck = Mock(side_effect=pages)
    repo = NS(full_name=env["GITHUB_REPOSITORY"], get_pull=lambda _: pr, get_workflow_run=lambda _: run)
    command = j.check_command

    def check_command(repo, pull_request, depth):
        # Mutate while the command read is the current request. Confirmation has
        # to observe the run and comment that exist after this returns.
        mode = state.get("during")
        if mode == "fail":
            run.raw_data.update(status="completed", conclusion="failure")
        elif mode == "stale":
            run.raw_data.update(status="completed", conclusion="stale")
        elif mode == "tamper":
            live[status.id] += " "
        elif mode == "summary":
            live[state["summary_id"]] += " "
        elif mode == "deliver":
            live[status.id] = state["deliver_body"]
        return command(repo, pull_request, depth)

    replies = [NS(status_code=302, headers={"Location": "https://example.invalid/archive"}),
               NS(status_code=200, content=blob, raise_for_status=lambda: None)]
    with patch.dict(os.environ, env, clear=True), patch.object(j.engine, "CONFIG", Path(state["config"])), \
            patch.object(j, "github", return_value=NS(get_repo=lambda _: repo)), \
            patch.object(requests, "get", side_effect=replies), patch.object(j.time, "sleep"), \
            patch.object(sys, "argv", ["review_jobs.py", "finalize"]), \
            patch.object(j, "infer", side_effect=AssertionError) as infer, \
            patch.object(j, "publish_artifact", side_effect=AssertionError) as publish, \
            patch.object(j, "check_command", check_command), patch.object(j, "check_pr", check_pr):
        rc = j.main()
        assert not infer.called and not publish.called and not pr.writes
    print(json.dumps(dict(body=live[status.id], edits=len(edits), reads=run.requester.requestJsonAndCheck.call_count)))
    return rc


def fresh(state, expected):
    proc = subprocess.run([sys.executable, "-B", "-m", "scripts.test_review_delivery"], cwd=j.engine.ROOT,
                          input=json.dumps(state), text=True, capture_output=True, timeout=25,
                          env={"PATH": os.environ["PATH"]})
    if proc.returncode != expected:
        raise AssertionError((proc.returncode, proc.stderr[:240]))
    return json.loads(proc.stdout.splitlines()[-1])


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        case = fixtures.JobTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.build([fixtures.finding(path="app.py")])
        status = j.publish_artifact(case.artifact, case.head_dir)
        record = case.completion()
        archive = case.root / "completion.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.write(case.root / "completion.json", "completion.json")
            for page in (case.root / "pages").glob("*.part"):
                z.write(page, "pages/" + page.name)
        run = dict(run_data(record), status="in_progress", conclusion=None)
        self.state = dict(env=dict(case.env, REVIEW_STATUS_ID=str(status), REVIEW_UPLOAD_ID="73"),
                          head=case.pr.head.sha, run=run, archive=str(archive), config=str(case.config),
                          upload=73, digest="sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest(),
                          comments=[dict(c.raw_data, body=c.body) for c in case.pr.comments.values()])
        self.status = next(c for c in self.state["comments"] if c["id"] == status)
        self.summary = next(c for c in self.state["comments"] if c["id"] == record["summary"])

    def test_pending_notice_cannot_revive_terminal_or_unbound_run(self):
        run = self.state["run"]
        for change in (dict(status="completed", conclusion="failure"),
                       dict(status="completed", conclusion="stale"),
                       dict(status="completed", conclusion="neutral"),
                       dict(status="completed", conclusion="skipped"),
                       dict(status="completed", conclusion="timed_out"),
                       dict(status="completed", conclusion="startup_failure"),
                       dict(status="completed", conclusion="action_required"),
                       dict(status="completed", conclusion="cancelled"),
                       dict(status="completed", conclusion="success"),
                       dict(status="in_progress", conclusion="success"),
                       dict(status="cancelled"),
                       dict(run_attempt=True), dict(id=124), dict(triggering_actor={}),
                       dict(actor=None), dict(repository=None), dict(head_repository=None),
                       dict(referenced_workflows=[]), dict(head_repository={})):
            with self.subTest(fields=change):
                self.assertEqual(0, fresh(dict(self.state, run=dict(run, **change)), 1)["edits"])
        del run["conclusion"]
        self.assertEqual(0, fresh(self.state, 1)["edits"])

    def test_new_job_and_changed_command_cannot_inherit_confirmation(self):
        env = self.state["env"]
        self.status["body"] = fresh(self.state, 0)["body"]
        for change in (dict(GITHUB_RUN_ID="777"), dict(GITHUB_RUN_ATTEMPT="2"),
                       dict(REVIEW_SOURCE_SHA="f" * 40), dict(REVIEW_UPLOAD_ID="74")):
            with self.subTest(fields=change):
                self.assertEqual(0, fresh(dict(self.state, env=dict(env, **change)), 1)["edits"])
        command = next(c for c in self.state["comments"] if c["id"] == 9)
        command["body"] = "/review deep"
        self.assertEqual(0, fresh(self.state, 1)["edits"])

    def test_lost_ack_then_fresh_readback(self):
        reply = fresh(dict(self.state, lost=True, absent=3), 1)
        self.assertEqual((1, 4), (reply["edits"], reply["reads"]))
        self.assertIn("state=success", reply["body"])
        self.status["body"] = reply["body"]
        self.assertEqual(dict(reply, edits=0, reads=1), fresh(self.state, 0))

    def test_readback_requires_original_live_run_and_unchanged_delivery(self):
        self.status["body"] = fresh(self.state, 0)["body"]
        for key, value in (("id", 456), ("run_attempt", 2), ("status", "completed"),
                           ("conclusion", "failure"), ("actor", {}), ("referenced_workflows", []),
                           ("path", "other"), ("head_sha", "0"*40)):
            with self.subTest(key=key):
                run = dict(self.state["run"], **{key: value})
                self.assertEqual(0, fresh(dict(self.state, run=run), 1)["edits"])
        for change in (dict(head="e"*40), dict(upload=74), dict(digest="sha256:"+"0"*64)):
            self.assertEqual(0, fresh(dict(self.state, **change), 1)["edits"])
        for row, change in ((self.status, {"body": self.status["body"]+" "}),
                            (self.summary, {"body": self.summary["body"]+" "}),
                            (self.status, {"user": f.JOSH}), (self.status, {"body": "Incomplete review."})):
            with patch.dict(row, change):
                self.assertEqual(0, fresh(self.state, 1)["edits"])

    def test_checks_cannot_publish_a_terminal_or_changed_comment(self):
        pending = self.status["body"]
        delivered = fresh(self.state, 0)["body"]
        self.status["body"] = pending
        for mode in ("fail", "stale", "tamper", "summary"):
            with self.subTest(mode=mode):
                extra = {"summary_id": self.summary["id"]} if mode == "summary" else {}
                self.assertEqual(0, fresh(dict(self.state, during=mode, **extra), 1)["edits"])
                self.status["body"] = pending
        reply = fresh(dict(self.state, during="deliver", deliver_body=delivered), 0)
        self.assertEqual(dict(body=delivered, edits=0, reads=1), reply)

    def test_push_during_confirmation_reads_refuses_the_edit(self):
        # Finalize checks the PR earlier, again before the confirmation reads, and
        # once more just before the edit. A push visible during the reads must stop it.
        self.assertEqual(0, fresh(dict(self.state, during="push", push_after=2), 1)["edits"])


if __name__ == "__main__":
    sys.exit(offline(json.load(sys.stdin)))
