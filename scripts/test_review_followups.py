# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed state transitions for workflow-owned threads and coverage chains."""

import base64
import copy
import hashlib
import io
import json
import unittest
import zipfile
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, call, patch

from scripts import review_followups as f

REPO = "example/project"
HEAD, BASE, SOURCE, PROFILE = [x * 40 for x in "abcd"]


def binding(head=HEAD):
    return dict(repository=REPO, number=1, head=head, base=BASE, reviewer=SOURCE,
                profile_sha=PROFILE, profile_hash="e" * 64, common_config="f" * 64,
                depth="default", models=["anthropic/claude-sonnet-5-5", "gpt-6-luna"])


def evidence(head=HEAD, run=123, parent=None, start=None):
    ctx = binding(head)
    record = dict(version=2, context=ctx, key=hashlib.sha256(json.dumps(ctx, sort_keys=True).encode()).hexdigest(),
                repository=REPO, number=1, head=head, base=BASE, depth="default", summary=8,
                digest=f.digest("summary"), run_id=run, findings=[], roots=[],
                scope=dict(kind="incremental" if parent else "full", to=head,
                           **{"from": start or BASE}, parent=parent, full_head=parent is None))
    payload = {k: v for k, v in record.items() if k != "digest"}
    record["digest"] = f.digest("summary\n<!-- agent-review-result:v1 " + base64.b64encode(f.canonical(payload).encode()).decode() + " -->")
    return record


def comments(record):
    payload = {k: v for k, v in record.items() if k != "digest"}
    manifest = "<!-- agent-review-result:v1 " + base64.b64encode(f.canonical(payload).encode()).decode() + " -->"
    summary = NS(id=8, body="summary\n" + manifest, user=NS(**f.BOT))
    body = (f"<!-- agent-review-status:v1 state=success key={record['key']} summary={record['summary']} digest={record['digest']} -->\n"
            + manifest)
    status = NS(id=9, body=body, user=NS(**f.BOT))
    return status, {8: summary, 9: status}


def run_data(record):
    return dict(id=record["run_id"], run_attempt=1, event="issue_comment", status="completed", conclusion="success",
                path=".github/workflows/agent-review.yaml", head_sha=PROFILE,
                repository={"full_name": REPO}, head_repository={"full_name": REPO}, actor=f.JOSH,
                triggering_actor=f.JOSH, referenced_workflows=[{
                    "path": f"pipelab-org/agent-review/.github/workflows/agent-review-reusable.yaml@{SOURCE}", "sha": SOURCE}])



class ReplyCommandTests(unittest.TestCase):
    def test_only_resolve_and_ask_are_commands(self):
        self.assertEqual(("resolve", ""), f.reply_command("/resolve\t \n"))
        self.assertEqual(("resolve", ""), f.reply_command("/Resolve\t \n"))
        self.assertEqual(("resolve", ""), f.reply_command("/RESOLVE"))
        self.assertEqual(("ask", "why?"), f.reply_command("/ask why?"))
        self.assertEqual(("ask", "why?"), f.reply_command("/Ask why?"))
        self.assertEqual(("ask", f.DEFAULT_QUESTION), f.reply_command("/ASK"))
        self.assertEqual(("ask", "line 2\nline 3"), f.reply_command("/ask\tline 2\nline 3"))
        self.assertEqual(("ask", f.DEFAULT_QUESTION), f.reply_command("/ask \n"))
        for body in ("", "Fixed, thanks.", "/askwhy", "please /ask why", "/as\u212a why",
                     "/resolve please", "@agent-review /ask", " /ask why", "\n/resolve", None, 7):
            self.assertEqual((None, ""), f.reply_command(body), body)


class RecordTests(unittest.TestCase):
    def test_record_requires_complete_structured_context_and_intact_summary(self):
        good = evidence()
        c, all_comments = comments(good)
        self.assertEqual(good, f.parse_record(c, all_comments))
        mutations = [dict(good, version=True), dict(good, run_id=True), dict(good, number=True),
                     dict(good, summary=True), dict(good, findings=[None]), dict(good, context=dict(good["context"], reviewer="main")),
                     dict(good, digest="0" * 64), dict(good, scope=dict(good["scope"], full_head=False)),
                     dict(good, scope=dict(good["scope"], kind="partial")), dict(good, key="0" * 64),
                     dict(good, roots=[dict(id=1, review_id=2, digest="0" * 64, path="x", commit="bad")])]
        for broken in mutations:
            c, cs = comments(broken)
            with self.subTest(broken=broken):
                self.assertIsNone(f.parse_record(c, cs))
        c, cs = comments(good)
        cs[8].body += "tampered"
        self.assertIsNone(f.parse_record(c, cs))
        c, cs = comments(good)
        c.user.id = 1
        self.assertIsNone(f.parse_record(c, cs))
        c, cs = comments(good)
        c.body += "\n" + c.body.split("\n")[1]
        self.assertIsNone(f.parse_record(c, cs))

    def test_summary_and_status_must_bind_identical_findings(self):
        good = evidence()
        status, cs = comments(good)
        payload = {k: v for k, v in good.items() if k != "digest"}
        payload["findings"] = [{"path": "src/file.py", "line": 1, "end_line": 1,
                                "title": "Changed finding", "body": "Different summary"}]
        forged = "<!-- agent-review-result:v1 " + base64.b64encode(f.canonical(payload).encode()).decode() + " -->"
        status.body = status.body.split("\n")[0] + "\n" + forged
        self.assertIsNone(f.parse_record(status, cs))
        for name in ("number", "summary", "run_id"):
            for value in (True, 1.0, "1", 0, -1, None):
                bad = copy.deepcopy(good)
                bad[name] = value
                c, all_comments = comments(bad)
                with self.subTest(name=name, value=value):
                    self.assertIsNone(f.parse_record(c, all_comments))

    def test_duplicate_json_and_malformed_base64_are_refused(self):
        record = evidence()
        c, cs = comments(record)
        raw = f.canonical(record).replace('"version":2', '"version":2,"version":2')
        c.body = c.body.split("\n")[0] + "\n<!-- agent-review-result:v1 " + base64.b64encode(raw.encode()).decode() + " -->"
        self.assertIsNone(f.parse_record(c, cs))
        c.body = c.body.split("\n")[0] + "\n<!-- agent-review-result:v1 AA= -->"
        self.assertIsNone(f.parse_record(c, cs))

    def test_successful_loaded_workflow_and_source_must_match(self):
        record = evidence()
        good = run_data(record)
        self.assertTrue(f.trusted_run(NS(raw_data=good), record))
        for key, value in (("run_attempt", 2), ("event", "workflow_dispatch"), ("conclusion", "failure"),
                           ("status", "in_progress"), ("path", ".github/workflows/other.yaml"),
                           ("head_sha", "a" * 40), ("actor", {"login": "other"}),
                           ("referenced_workflows", []), ("head_repository", {"full_name": "fork/project"})):
            with self.subTest(key=key):
                self.assertFalse(f.trusted_run(NS(raw_data=dict(good, **{key: value})), record))

    def test_comment_is_insufficient_without_matching_immutable_artifact(self):
        record = evidence()
        c, cs = comments(record)
        repo, pr = MagicMock(), MagicMock()
        pr.get_issue_comments.return_value = list(cs.values())
        artifact = NS(name="agent-review-completion", expired=False)
        run = NS(raw_data=run_data(record), get_artifacts=lambda: [artifact])
        repo.get_workflow_run.return_value = run
        self.assertEqual({123: record}, f.verified_records(repo, pr, binding(), lambda a: record))
        for loader in (lambda a: {}, lambda a: (_ for _ in ()).throw(ValueError("unavailable"))):
            self.assertEqual({}, f.verified_records(repo, pr, binding(), loader))
        artifact.expired = True
        self.assertEqual({}, f.verified_records(repo, pr, binding(), lambda a: record))
        artifact.expired = False
        for key, value in (("reviewer", "0" * 40), ("profile_sha", "0" * 40), ("profile_hash", "0" * 64), ("depth", "deep"),
                           ("models", ["different"]), ("base", "0" * 40), ("common_config", "0" * 64)):
            with self.subTest(key=key):
                self.assertEqual({}, f.verified_records(repo, pr, dict(binding(), **{key: value}), lambda a: record))

    def test_archive_digest_paths_and_authorization_redirect(self):
        # No real network. Check exact archive bytes and token removal on the
        # signed URL, plus malformed ZIP and metadata boundaries.
        try:
            import requests
        except ImportError:
            self.skipTest("requests is exercised in the pinned runtime")
        record = evidence()
        def archive(name="completion.json", content=None):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w") as bundle:
                bundle.writestr(name, f.canonical(record) if content is None else content)
            return stream.getvalue()
        def artifact(data):
            return NS(archive_download_url="https://api.github.com/repos/example/project/actions/artifacts/9/zip",
                      raw_data={"digest": "sha256:" + hashlib.sha256(data).hexdigest()})
        for name, content, okay in (("completion.json", None, True), ("../completion.json", None, False),
                                    ("completion.json", "x" * (f.MAX_DATA_BYTES + 1), False)):
            data = archive(name, content)
            with patch.object(requests, "get", side_effect=[NS(status_code=302, headers={"Location": "https://storage.example/archive?sig=fixture"}),
                    NS(status_code=200, content=data, raise_for_status=lambda: None)]) as get:
                if okay:
                    self.assertEqual(record, f.download_record(artifact(data), "fixture-token", 300))
                else:
                    with self.assertRaises(f.FollowupAbort):
                        f.download_record(artifact(data), "fixture-token", 300)
                self.assertNotIn("headers", get.call_args_list[1].kwargs)
                self.assertFalse(get.call_args_list[1].kwargs["allow_redirects"])
        data = archive()
        with patch.object(requests, "get", side_effect=[NS(status_code=302, headers={"Location": "https://storage.example/archive"}),
                    NS(status_code=200, content=data + b"tampered", raise_for_status=lambda: None)]), self.assertRaises(f.FollowupAbort):
            f.download_record(artifact(data), "fixture-token", 300)

        for code in (404, 500, 502, 503, 504):
            with self.subTest(transient_zip=code), patch.object(
                    requests, "get", return_value=NS(status_code=code, headers={}, json=lambda: {})):
                with self.assertRaises(f.TransientArtifactError) as caught:
                    f.download_record(artifact(data), "fixture-token", 300)
                self.assertEqual(code, caught.exception.status)
            with self.subTest(transient_blob=code), patch.object(
                    requests, "get", side_effect=[
                        NS(status_code=302, headers={"Location": "https://storage.example/archive"}),
                        NS(status_code=code, content=b"", raise_for_status=lambda: None),
                    ]):
                with self.assertRaises(f.TransientArtifactError) as caught:
                    f.download_record(artifact(data), "fixture-token", 300)
                self.assertEqual(code, caught.exception.status)

        for code in (200, 401, 403, 410, 501):
            with self.subTest(definitive_zip=code), patch.object(
                    requests, "get", return_value=NS(status_code=code, headers={}, json=lambda: {})):
                with self.assertRaises(f.FollowupAbort) as caught:
                    f.download_record(artifact(data), "fixture-token", 300)
                self.assertNotIsInstance(caught.exception, f.TransientArtifactError)

        # Second redirect on blob response fails closed even with valid bytes and digest (R1-1).
        for code in (302, 307):
            with self.subTest(blob_redirect=code):
                blob = requests.Response()
                blob.status_code = code
                blob._content = data
                blob.headers["Location"] = "https://other.example/archive"
                with patch.object(requests, "get", side_effect=[
                        NS(status_code=302, headers={"Location": "https://storage.example/archive"}),
                        blob,
                ]):
                    with self.assertRaises(f.FollowupAbort) as caught:
                        f.download_record(artifact(data), "fixture-token", 300)
                    self.assertNotIsInstance(caught.exception, f.TransientArtifactError)

        # Malformed redirect port is rejected before calling requests.get, and _get_once_more
        # never retries deterministic RequestException subclasses such as InvalidURL (R1-2).
        with patch.object(requests, "get", side_effect=[
                NS(status_code=302, headers={"Location": "https://storage.example:bad/abc?sig=fixture"}),
        ]) as get:
            with self.assertRaisesRegex(f.FollowupAbort, "Invalid artifact redirect"):
                f.download_record(artifact(data), "fixture-token", 300)
            self.assertEqual(1, get.call_count)
        url_calls = []
        def bad_url(*args, **kwargs):
            url_calls.append(args)
            raise requests.exceptions.InvalidURL("bad port")
        with self.assertRaises(requests.exceptions.InvalidURL):
            f._get_once_more(bad_url, "https://storage.example:bad/abc")
        self.assertEqual(1, len(url_calls))

        # Interrupted response bodies (ChunkedEncodingError) still recover via the single transport retry (R2-1).
        with patch.object(requests, "get", side_effect=[
                NS(status_code=302, headers={"Location": "https://storage.example/archive"}),
                requests.exceptions.ChunkedEncodingError("Response ended prematurely"),
                NS(status_code=200, content=data, raise_for_status=lambda: None),
        ]) as get:
            self.assertEqual(record, f.download_record(artifact(data), "fixture-token", 300))
            self.assertEqual(3, get.call_count)

    def test_verified_records_retries_transient_5xx_and_never_silently_drops_covered_proof(self):
        record = evidence()
        status_comment, all_comments = comments(record)
        run = NS(raw_data=run_data(record), get_artifacts=lambda: [NS(name="agent-review-completion", expired=False)])

        class GH503(Exception):
            status = 503

        # 1. Transient 503 on comment listing recovers and keeps prior coverage (prevents re-buy).
        list_calls = [0]
        def flaky_comments():
            list_calls[0] += 1
            if list_calls[0] == 1:
                raise GH503("temporary outage")
            return list(all_comments.values())

        pr = NS(get_issue_comments=flaky_comments)
        repo = NS(get_workflow_run=lambda _: run)
        with patch.object(f.reliability.OBSERVER, "budget", f.reliability.WaitBudget(10)), \
                patch.object(f.time, "sleep") as sleep:
            found = f.verified_records(repo, pr, binding(), lambda _: record)
        self.assertEqual({123: record}, found)
        self.assertEqual([call(1)], sleep.call_args_list)

        # 2. Persistent 503 on comment listing raises instead of silently returning {} (prevents re-buy).
        pr_down = NS(get_issue_comments=lambda: (_ for _ in ()).throw(GH503("outage")))
        with patch.object(f.reliability.OBSERVER, "budget", f.reliability.WaitBudget(10)), \
                patch.object(f.time, "sleep") as sleep, self.assertRaises(GH503):
            f.verified_records(repo, pr_down, binding(), lambda _: record)
        self.assertEqual([call(1), call(2)], sleep.call_args_list)

        # 3. Transient 503 on artifact load for a matching-policy record recovers; persistent 503 raises;
        # historical 404 skips immediately with zero sleeps.
        pr_ok = NS(get_issue_comments=lambda: list(all_comments.values()))
        load_calls = [0]
        def flaky_load(_):
            load_calls[0] += 1
            if load_calls[0] == 1:
                raise f.TransientArtifactError("Completion artifact unavailable", status=503)
            return record

        with patch.object(f.reliability.OBSERVER, "budget", f.reliability.WaitBudget(10)), \
                patch.object(f.time, "sleep") as sleep:
            self.assertEqual({123: record}, f.verified_records(repo, pr_ok, binding(), flaky_load))
        self.assertEqual([call(1)], sleep.call_args_list)

        with patch.object(f.reliability.OBSERVER, "budget", f.reliability.WaitBudget(10)), \
                patch.object(f.time, "sleep") as sleep, self.assertRaises(f.TransientArtifactError):
            f.verified_records(repo, pr_ok, binding(), lambda _: (_ for _ in ()).throw(
                f.TransientArtifactError("Completion artifact unavailable", status=503)))
        self.assertEqual([call(1), call(2)], sleep.call_args_list)

        with patch.object(f.reliability.OBSERVER, "budget", f.reliability.WaitBudget(10)), \
                patch.object(f.time, "sleep") as sleep:
            self.assertEqual({}, f.verified_records(repo, pr_ok, binding(), lambda _: (_ for _ in ()).throw(
                f.TransientArtifactError("Completion artifact unavailable", status=404))))
        sleep.assert_not_called()

        # 4. Real PyGithub lazy PaginatedList recovers from page-1 and page-2 503s and discards partial pages.
        try:
            from github.Artifact import Artifact
            from github.GithubException import GithubException
            from github.IssueComment import IssueComment
            from github.PaginatedList import PaginatedList
        except ImportError:
            self.skipTest("PyGithub is exercised in the pinned runtime")

        def comment_json(c):
            return {"id": c.id, "body": c.body, "user": {"login": c.user.login, "id": c.user.id, "type": c.user.type}}

        summary_c = all_comments[record["summary"]]
        status_c = status_comment
        decoy_record = evidence(run=888)
        decoy_status, decoy_comments = comments(decoy_record)
        decoy_summary = NS(id=88, body=decoy_comments[decoy_record["summary"]].body, user=decoy_status.user)
        decoy_status = NS(id=99, body=decoy_status.body.replace(f"summary={decoy_record['summary']}", "summary=88"), user=decoy_status.user)
        comments_url = "https://api.github.com/repos/example/project/issues/1/comments"
        comments_p2 = comments_url + "?page=2"
        next_comments = {"link": f'<{comments_p2}>; rel="next"'}

        def make_requester(responses):
            seq = iter(responses)
            urls = []
            def request_json(verb, url, parameters=None, headers=None, input=None):
                urls.append(url)
                nxt = next(seq)
                if isinstance(nxt, BaseException):
                    raise nxt
                return nxt
            return NS(requestJsonAndCheck=request_json, per_page=30, is_not_lazy=False), urls

        # 4a. Issue comments: page-1 503, then attempt 2 page-1 (decoy) + page-2 503, then clean 2-page listing.
        c_req, c_urls = make_requester([
            GithubException(503, {"message": "unavailable"}, {}),
            (next_comments, [comment_json(decoy_summary), comment_json(decoy_status)]),
            GithubException(503, {"message": "page2 unavailable"}, {}),
            (next_comments, [comment_json(summary_c)]),
            ({}, [comment_json(status_c)]),
        ])
        seen_runs = []
        def get_run(rid):
            seen_runs.append(rid)
            return run
        pr_lazy = NS(get_issue_comments=lambda: PaginatedList(IssueComment, c_req, comments_url, None))
        with patch.object(f.reliability.OBSERVER, "budget", f.reliability.WaitBudget(10)), \
                patch.object(f.time, "sleep") as sleep:
            found = f.verified_records(NS(get_workflow_run=get_run), pr_lazy, binding(), lambda _: record)
        self.assertEqual({123: record}, found)
        self.assertEqual([123], seen_runs)
        self.assertEqual([comments_url, comments_url, comments_p2, comments_url, comments_p2], c_urls)
        self.assertEqual([call(1), call(2)], sleep.call_args_list)

        # 4b. Run artifacts: page-1 503, then attempt 2 page-1 (decoy completion artifact) + page-2 503,
        # then clean 2-page listing (proves partial page-1 artifact is discarded, not combined with page 2).
        artifacts_url = "https://api.github.com/repos/example/project/actions/runs/123/artifacts"
        artifacts_p2 = artifacts_url + "?page=2"
        next_artifacts = {"link": f'<{artifacts_p2}>; rel="next"'}
        a_req, a_urls = make_requester([
            GithubException(503, {"message": "unavailable"}, {}),
            (next_artifacts, {"total_count": 2, "artifacts": [
                {"id": 70, "name": "agent-review-completion", "expired": False},
            ]}),
            GithubException(503, {"message": "page2 unavailable"}, {}),
            (next_artifacts, {"total_count": 2, "artifacts": [
                {"id": 72, "name": "agent-review-outcome", "expired": False},
            ]}),
            ({}, {"total_count": 2, "artifacts": [
                {"id": 73, "name": "agent-review-completion", "expired": False},
            ]}),
        ])
        run_lazy = NS(
            raw_data=run_data(record),
            get_artifacts=lambda: PaginatedList(Artifact, a_req, artifacts_url, None, list_item="artifacts"),
        )
        repo_lazy = NS(get_workflow_run=lambda _: run_lazy)
        loaded_ids = []
        def load_by_id(art):
            loaded_ids.append(art.id)
            return record
        with patch.object(f.reliability.OBSERVER, "budget", f.reliability.WaitBudget(10)), \
                patch.object(f.time, "sleep") as sleep:
            found = f.verified_records(repo_lazy, pr_ok, binding(), load_by_id)
        self.assertEqual({123: record}, found)
        self.assertEqual([73], loaded_ids)
        self.assertEqual([artifacts_url, artifacts_url, artifacts_p2, artifacts_url, artifacts_p2], a_urls)
        self.assertEqual([call(1), call(2)], sleep.call_args_list)


def evidence3(head=HEAD, run=123, findings=(), roots=(), parent=None, start=None):
    """A v3 record: the bounded root with its comment digest, and the pages that carry the lists."""
    base = evidence(head, run, parent=parent, start=start)
    full = {k: v for k, v in base.items() if k != "digest"}
    full.update(findings=list(findings), roots=list(roots), receipt={"passes": []}, continuations=[])
    root, pages = f.paged(full)
    record = dict(root)
    record["digest"] = f.digest("summary\n<!-- agent-review-result:v1 " + base64.b64encode(f.canonical(root).encode()).decode() + " -->")
    return record, pages


def finding(index, size=900):
    return {"path": "src/file.py", "line": index + 1, "end_line": index + 1, "title": f"Finding {index}",
            "body": f"Mechanism {index}: " + "evidence " * (size // 9)}


class PagedEvidenceTests(unittest.TestCase):
    def test_a_v3_root_is_bounded_validated_and_never_carries_the_lists(self):
        record, pages = evidence3(findings=[finding(i) for i in range(5)])
        status, cs = comments(record)
        self.assertEqual(record, f.parse_record(status, cs))
        self.assertLess(len(f.canonical(record).encode()), f.MAX_DATA_BYTES)
        def consistent(broken):
            # Recompute the comment digest so that only the record's own shape can reject it.
            payload = {k: v for k, v in broken.items() if k != "digest"}
            manifest = "<!-- agent-review-result:v1 " + base64.b64encode(f.canonical(payload).encode()).decode() + " -->"
            return comments(dict(broken, digest=f.digest("summary\n" + manifest)))
        c, all_comments = consistent(record)
        self.assertIsNotNone(f.parse_record(c, all_comments), "the consistent rebuild of a good root is accepted")
        for key in f.BULK:
            with self.subTest(key=key):
                c, all_comments = consistent(dict(record, **{key: []}))
                self.assertIsNone(f.parse_record(c, all_comments))
        for mutate in (lambda e: e.update(pages=0), lambda e: e.update(bytes=0), lambda e: e.update(pages=e["pages"] + 1),
                       lambda e: e.update(chain="g" * 64), lambda e: e.update(chain="a" * 63),
                       lambda e: e.update(extra=1), lambda e: e.pop("chain"), lambda e: e.update(bytes=True)):
            broken = copy.deepcopy(record)
            mutate(broken["evidence"])
            c, all_comments = consistent(broken)
            with self.subTest(mutate=mutate):
                self.assertIsNone(f.parse_record(c, all_comments))
        legacy = dict(record, version=2)
        c, all_comments = consistent(legacy)
        self.assertIsNone(f.parse_record(c, all_comments), "v2 must carry its lists inline")

    def test_evidence_beyond_the_shared_data_bound_pages_and_reassembles_exactly(self):
        items = [finding(i, 1100) for i in range(160)]
        record, pages = evidence3(findings=items)
        self.assertGreater(record["evidence"]["bytes"], f.MAX_DATA_BYTES)
        self.assertGreater(len(pages), 2)
        self.assertEqual(record["evidence"]["pages"], len(pages))
        self.assertTrue(all(len(p) == f.MAX_DATA_BYTES for p in pages[:-1]) and 0 < len(pages[-1]) <= f.MAX_DATA_BYTES)
        full = f.assemble(record, pages)
        self.assertEqual(items, full["findings"])
        self.assertEqual(record, f.record_root(full))

    def test_missing_extra_reordered_altered_and_resized_pages_never_assemble(self):
        record, pages = evidence3(findings=[finding(i, 1100) for i in range(160)])
        flipped = bytearray(pages[1]); flipped[7] ^= 1
        cases = {"dropped last": pages[:-1], "extra": pages + [b"{}"], "reordered": [pages[1], pages[0], *pages[2:]],
                 "altered": [pages[0], bytes(flipped), *pages[2:]], "short middle": [pages[0], pages[1][:-1], *pages[2:]],
                 "short last": pages[:-1] + [pages[-1][:-1]], "empty": [], "not bytes": ["x"] * len(pages)}
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(f.FollowupAbort):
                f.assemble(record, bad)
        for mutate in (lambda e: e.update(chain="0" * 64), lambda e: e.update(bytes=e["bytes"] + 1)):
            broken = copy.deepcopy(record)
            mutate(broken["evidence"])
            with self.assertRaises(f.FollowupAbort):
                f.assemble(broken, pages)
        with self.assertRaises(f.FollowupAbort):
            f.assemble(dict(record, version=2), pages)
        # A consistent re-paging of tampered content still fails: the lists must be well formed.
        for bulk in ({"findings": [None], "roots": [], "receipt": {}, "continuations": []},
                     {"findings": [], "roots": [{"id": 1}], "receipt": {}, "continuations": []},
                     {"findings": [], "roots": [], "receipt": {}, "continuations": [{"id": 1}]},
                     {"findings": [], "roots": [], "receipt": {}}):
            raw = f.canonical(bulk).encode()
            chunks = [raw[i:i + f.MAX_DATA_BYTES] for i in range(0, len(raw), f.MAX_DATA_BYTES)]
            forged = dict(record, evidence={"pages": len(chunks), "bytes": len(raw), "chain": f.page_chain(chunks)})
            with self.assertRaises(f.FollowupAbort):
                f.assemble(forged, chunks)

    def test_the_artifact_holds_exactly_the_root_and_its_pages(self):
        try:
            import requests
        except ImportError:
            self.skipTest("requests is exercised in the pinned runtime")
        record, pages = evidence3(findings=[finding(i, 1100) for i in range(160)])
        def archive(extra=None, drop=None, rename=None, root=None):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w") as bundle:
                bundle.writestr("completion.json", f.canonical(root or record))
                for number, page in enumerate(pages, 1):
                    name = f.PAGE_NAME.format(number)
                    if name != drop:
                        bundle.writestr((rename or {}).get(name, name), page)
                for name, data in (extra or {}).items():
                    bundle.writestr(name, data)
            return stream.getvalue()
        def load(data):
            artifact = NS(archive_download_url="https://api.github.com/repos/example/project/actions/artifacts/9/zip",
                          raw_data={"digest": "sha256:" + hashlib.sha256(data).hexdigest()})
            with patch.object(requests, "get", side_effect=[NS(status_code=302, headers={"Location": "https://storage.example/a"}),
                                                            NS(status_code=200, content=data, raise_for_status=lambda: None)]):
                return f.download_record(artifact, "fixture-token", 300)
        self.assertEqual(160, len(load(archive())["findings"]))
        bad = {"extra file": archive(extra={"notes.txt": b"x"}), "missing page": archive(drop=f.PAGE_NAME.format(2)),
               "traversal": archive(rename={f.PAGE_NAME.format(1): "../pages/000001.part"}),
               "wrong number": archive(rename={f.PAGE_NAME.format(1): "pages/000009.part"}),
               "oversized page": archive(rename={}, extra={f.PAGE_NAME.format(len(pages) + 1): b"x" * (f.MAX_DATA_BYTES + 1)}),
               "duplicate entry": archive(extra={"completion.json": f.canonical(record)})}
        for name, data in bad.items():
            with self.subTest(name), self.assertRaises((f.FollowupAbort, ValueError, KeyError)):
                load(data)
        # Reject a forged page count before enumerating its names. The sentinel prevents
        # a neutralized guard from allocating an attacker-sized list during the test.
        forged = dict(record, evidence=dict(record["evidence"], pages=10 ** 12, bytes=f.MAX_DATA_BYTES * 10 ** 12))
        data = archive(root=forged)
        with patch.object(f, "PAGE_NAME") as names:
            names.format.side_effect = AssertionError("untrusted page count was enumerated")
            with self.assertRaises(f.FollowupAbort):
                load(data)
            names.format.assert_not_called()

    def test_v3_verification_needs_the_assembled_lists_and_v2_keeps_its_own_contract(self):
        def proven(record, loader):
            _, cs = comments(record)
            repo, pr = MagicMock(), MagicMock()
            pr.get_issue_comments.return_value = list(cs.values())
            run = NS(raw_data=run_data(record), get_artifacts=lambda: [NS(name="agent-review-completion", expired=False)])
            repo.get_workflow_run.return_value = run
            return f.verified_records(repo, pr, binding(), loader)

        old = evidence()
        self.assertEqual({123: old}, proven(old, lambda a: old))
        new, pages = evidence3(findings=[finding(0)])
        full = f.assemble({k: v for k, v in new.items() if k != "digest"}, pages)
        self.assertEqual({123: dict(full, digest=new["digest"])}, proven(new, lambda a: dict(full, digest=new["digest"])))
        # The root alone, or a v2 loader result for a v3 comment (and the reverse), is never proof.
        self.assertEqual({}, proven(new, lambda a: new))
        self.assertEqual({}, proven(new, lambda a: old))
        self.assertEqual({}, proven(old, lambda a: dict(full, digest=new["digest"])))
        self.assertEqual({}, proven(new, lambda a: "not a record"))


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.repo = MagicMock()
        def compare(old, new):
            # Four commits in one ancestry, plus a divergent branch.
            order = [BASE, "1" * 40, "2" * 40, HEAD]
            if old == new:
                return NS(base_commit=NS(sha=old), merge_base_commit=NS(sha=old), status="identical")
            if old in order and new in order and order.index(old) < order.index(new):
                return NS(base_commit=NS(sha=old), merge_base_commit=NS(sha=old), status="ahead")
            return NS(base_commit=NS(sha=old), merge_base_commit=NS(sha=BASE), status="diverged")
        self.repo.compare.side_effect = compare

    def test_full_incremental_and_unchanged_chain(self):
        first = evidence("1" * 40)
        scope = f.scope_for(self.repo, binding(), {123: first})
        self.assertEqual("incremental", scope["kind"])
        self.assertEqual("1" * 40, scope["from"])
        self.assertFalse(scope["full_head"])
        second = evidence("2" * 40, 124, 123, "1" * 40)
        # Reverse order proves chain validation doesn't depend on API order.
        scope = f.scope_for(self.repo, binding(), {124: second, 123: first})
        self.assertEqual(124, scope["parent"])
        last = evidence(HEAD, 125, 124, "2" * 40)
        self.assertEqual("unchanged", f.scope_for(self.repo, binding(), {125: last, 123: first, 124: second})["kind"])

    def test_failed_missing_cyclic_or_divergent_parent_never_suppresses_review(self):
        cases = [{}, {124: evidence("2" * 40, 124, 123, "1" * 40)},
                 {124: evidence("2" * 40, 124, 124, "2" * 40)}, {123: evidence("9" * 40)}]
        for records in cases:
            with self.subTest(records=records):
                self.assertEqual("full", f.scope_for(self.repo, binding(), records)["kind"])
        first = evidence("1" * 40)
        second = evidence("2" * 40, 124, 123, "9" * 40)
        self.assertEqual(123, f.scope_for(self.repo, binding(), {123: first, 124: second})["parent"])

    def test_new_merge_base_invalidates_previous_full_context(self):
        previous = evidence("1" * 40)
        compare = self.repo.compare.side_effect
        def shifted(old, new):
            result = compare(old, new)
            if old == BASE and new == HEAD:
                result.merge_base_commit.sha = "1" * 40
            return result
        self.repo.compare.side_effect = shifted
        self.assertEqual("full", f.scope_for(self.repo, binding(), {123: previous})["kind"])

    def test_deciding_mutation_ancestry_guard_detects_force_push(self):
        record = evidence("9" * 40)
        self.assertEqual("full", f.scope_for(self.repo, binding(), {123: record})["kind"])
        with patch.object(f, "compare_ancestor", return_value=None):
            self.assertEqual("incremental", f.scope_for(self.repo, binding(), {123: record})["kind"])


class ReplyAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.user = dict(f.JOSH)
        self.data = dict(id=11, body="Why does this fail?", in_reply_to_id=10, pull_request_review_id=7,
                         commit_id=HEAD, original_commit_id=HEAD, path="src/file.py", created_at="2026-10-18T17:00:00Z",
                         updated_at="2026-10-18T17:00:00Z", pull_request_url=f"https://api.github.com/repos/{REPO}/pulls/1")
        self.live = NS(**self.data, user=NS(**self.user), raw_data=copy.deepcopy(self.data))
        self.repo = NS(full_name=REPO, owner=NS(login="example", type="Organization"))
        self.pr = NS(number=1, state="open", head=NS(sha=HEAD, repo=NS(full_name=REPO, fork=False)),
                     base=NS(sha=BASE, repo=NS(full_name=REPO)), get_review_comment=lambda i: self.live)
        self.event = dict(action="created", comment=dict(self.data, user=self.user), repository={"full_name": REPO}, pull_request={"number": 1})
        self.env = dict(GITHUB_EVENT_NAME="pull_request_review_comment", GITHUB_RUN_ATTEMPT="1",
                        GITHUB_ACTOR=self.user["login"], GITHUB_TRIGGERING_ACTOR=self.user["login"],
                        GITHUB_ACTOR_ID=str(self.user["id"]), GITHUB_REPOSITORY=REPO)

    def admit(self, membership=lambda *args: False):
        return f.admit_reply(self.event, self.env, self.repo, self.pr, membership)

    def test_josh_and_actual_current_org_member_only(self):
        self.assertIs(self.live, self.admit())
        self.user.update(login="member", id=123)
        self.live.user = NS(**self.user)
        self.env.update(GITHUB_ACTOR="member", GITHUB_TRIGGERING_ACTOR="member", GITHUB_ACTOR_ID="123")
        membership = MagicMock(return_value=True)
        self.assertIs(self.live, self.admit(membership))
        membership.assert_called_once_with("example", "member")
        with self.assertRaises(f.FollowupAbort):
            self.admit()
        self.repo.owner.type = "User"
        with self.assertRaises(f.FollowupAbort):
            self.admit(membership)

    def test_event_identity_rerun_edit_fork_closed_and_mismatch(self):
        for key, value in (("GITHUB_EVENT_NAME", "issue_comment"), ("GITHUB_RUN_ATTEMPT", "2"),
                           ("GITHUB_ACTOR_ID", "123"), ("GITHUB_TRIGGERING_ACTOR", "other")):
            old = self.env[key]
            self.env[key] = value
            with self.subTest(key=key), self.assertRaises(f.FollowupAbort):
                self.admit()
            self.env[key] = old
        self.event["action"] = "edited"
        with self.assertRaises(f.FollowupAbort): self.admit()
        self.event["action"] = "created"
        for key, value in (("body", "edited"), ("commit_id", "9" * 40), ("in_reply_to_id", None),
                           ("pull_request_url", "https://api.github.com/repos/other/project/pulls/1"),
                           ("created_at", "2026-10-18T17:00:01Z")):
            old = self.event["comment"][key]
            self.event["comment"][key] = value
            with self.subTest(key=key), self.assertRaises(f.FollowupAbort): self.admit()
            self.event["comment"][key] = old
        self.pr.state = "closed"
        with self.assertRaises(f.FollowupAbort): self.admit()
        self.pr.state = "open"
        self.pr.head.repo.fork = True
        with self.assertRaises(f.FollowupAbort): self.admit()
        self.pr.head.repo.fork = False
        self.user["type"] = "Bot"
        self.live.user.type = "Bot"
        with self.assertRaises(f.FollowupAbort): self.admit()

    def test_github_creation_clock_step_still_admits_same_head_reply(self):
        # The created event keeps equal timestamps. The refetch has the one-second
        # updated_at step GitHub stores on unedited replies.
        self.live.raw_data["updated_at"] = "2026-10-18T17:00:01Z"
        self.assertIs(self.live, self.admit())
        self.event["comment"]["updated_at"] = ""
        with self.assertRaises(f.FollowupAbort):
            self.admit()

    def test_earlier_commit_reply_still_requires_exact_event_and_full_commits(self):
        self.pr.head.sha = "9" * 40
        self.assertIs(self.live, self.admit())
        for field in ("commit_id", "original_commit_id"):
            original = self.event["comment"][field]
            for value in (None, "invalid"):
                self.live.raw_data[field] = self.event["comment"][field] = value
                with self.assertRaises(f.FollowupAbort): self.admit()
            self.live.raw_data[field] = self.event["comment"][field] = original

    def test_exact_root_manifest_review_and_digest_required(self):
        record = evidence()
        root = NS(id=10, user=NS(**f.BOT), body="Finding", path="src/file.py", commit_id=HEAD,
                  raw_data={"pull_request_review_id": 7, "original_commit_id": HEAD})
        review = NS(user=NS(**f.BOT), commit_id=HEAD, state="COMMENTED")
        self.pr.get_review_comment = lambda i: root
        self.pr.get_review = lambda i: review
        record["roots"] = [dict(id=10, review_id=7, digest=f.digest(root.body), path=root.path, commit=HEAD)]
        self.assertIs(root, f.owned_root(self.pr, self.live, {123: record}))
        with self.assertRaises(f.FollowupAbort): f.owned_root(self.pr, self.live, {})
        # commit_id follows the live head without changing the original identity.
        root.commit_id = "9" * 40
        self.pr.head.sha = root.commit_id
        self.assertIs(root, f.owned_root(self.pr, self.live, {123: record}))
        root.raw_data["original_commit_id"] = "8" * 40
        with self.assertRaises(f.FollowupAbort): f.owned_root(self.pr, self.live, {123: record})
        root.raw_data["original_commit_id"] = HEAD
        for obj, field, value in ((root, "body", "edited"),
                                  (root.user, "id", 1), (review, "state", "PENDING"),
                                  (root, "path", "other.py")):
            old = getattr(obj, field)
            setattr(obj, field, value)
            with self.subTest(field=field), self.assertRaises(f.FollowupAbort):
                f.owned_root(self.pr, self.live, {123: record})
            setattr(obj, field, old)


class ThreadStateTests(unittest.TestCase):
    def target_page(self, ids=(10,), **updates):
        value = {"id": "THREAD", "isResolved": False, "isOutdated": True,
            "comments": {"nodes": [{"databaseId": i} for i in ids],
                         "pageInfo": {"hasNextPage": False, "endCursor": None}}}
        value.update(updates)
        return {"data": {"node": value}}

    def test_target_snapshot_paginates_only_its_comments(self):
        first, second = self.target_page(), self.target_page((11,))
        first["data"]["node"]["comments"]["pageInfo"] = {"hasNextPage": True, "endCursor": "next"}
        query = MagicMock(side_effect=[({}, first), ({}, second)])
        fetch = MagicMock(side_effect=lambda i: NS(raw_data={"id": i}))
        pr = NS(get_review_comment=fetch, requester=NS(graphql_query=query))
        state, comments = f.thread_snapshot(pr, "THREAD", 10)
        self.assertEqual([{"id": 10}, {"id": 11}], comments)
        self.assertEqual({"id": "THREAD", "isResolved": False, "isOutdated": True}, state)
        self.assertEqual({"id": "THREAD", "cursor": "next"}, query.call_args.args[1])
        self.assertEqual([10, 11], [call.args[0] for call in fetch.call_args_list])

    def test_target_snapshot_rejects_unbound_partial_or_looped_state(self):
        bad = [dict(self.target_page(), errors=[{"message": "private"}]), self.target_page(()),
               self.target_page((99,)), self.target_page((True,)), self.target_page((10, 10))]
        for updates in ({"id": "other"}, {"isResolved": None}, {"isOutdated": 1}):
            bad.append(self.target_page(**updates))
        for page in ({"hasNextPage": None, "endCursor": "x"}, {"hasNextPage": True, "endCursor": ""}):
            data = self.target_page(); data["data"]["node"]["comments"]["pageInfo"] = page; bad.append(data)
        for data in bad:
            pr = NS(requester=NS(graphql_query=MagicMock(return_value=({}, data))))
            with self.subTest(data=data), self.assertRaises(f.FollowupAbort): f.thread_snapshot(pr, "THREAD", 10)
        first, second = self.target_page(), self.target_page((11,))
        for data in (first, second):
            data["data"]["node"]["comments"]["pageInfo"] = {"hasNextPage": True, "endCursor": "same"}
        pr = NS(requester=NS(graphql_query=MagicMock(side_effect=[({}, first), ({}, second)])))
        with self.assertRaises(f.FollowupAbort): f.thread_snapshot(pr, "THREAD", 10)

    def page(self, root=10, **updates):
        thread = dict(id="THREAD", isResolved=False, isOutdated=False, comments={"nodes": [{"databaseId": root}]})
        thread.update(updates)
        return {"data": {"node": {"reviewThreads": {"nodes": [thread],
            "pageInfo": {"hasNextPage": False, "endCursor": None}}}}}

    def test_graphql_pagination_and_resolve_response_are_verified(self):
        first, second = self.page(), self.page(11, id="NEXT")
        first["data"]["node"]["reviewThreads"]["pageInfo"] = {"hasNextPage": True, "endCursor": "cursor"}
        query = MagicMock(side_effect=[({}, first), ({}, second)])
        mutation = MagicMock(return_value=({}, {"thread": {"id": "THREAD", "isResolved": True}}))
        pr = NS(node_id="PR", requester=NS(graphql_query=query, graphql_named_mutation=mutation))
        self.assertEqual({10, 11}, set(f.review_threads(pr)))
        self.assertEqual({"id": "PR", "cursor": "cursor"}, query.call_args.args[1])
        f.resolve_thread(pr, "THREAD")
        self.assertEqual(("resolveReviewThread", {"threadId": "THREAD"}, "thread { id isResolved }"), mutation.call_args.args)
        for response in ({}, {"thread": {"id": "other", "isResolved": True}},
                         {"thread": {"id": "THREAD", "isResolved": False}}):
            mutation.return_value = {}, response
            with self.assertRaises(f.FollowupAbort): f.resolve_thread(pr, "THREAD")

    def test_graphql_partial_malformed_or_repeated_state_fails_closed(self):
        bad = [dict(self.page(), errors=[{"message": "private"}])]
        for updates in ({"id": ""}, {"isResolved": None}, {"isOutdated": 1},
                        {"comments": {"nodes": []}}, {"comments": {"nodes": [{"databaseId": True}]}}):
            bad.append(self.page(**updates))
        for page in ({"hasNextPage": None, "endCursor": "cursor"},
                     {"hasNextPage": True, "endCursor": ""}):
            data = self.page(); data["data"]["node"]["reviewThreads"]["pageInfo"] = page; bad.append(data)
        for data in bad:
            pr = NS(node_id="PR", requester=NS(graphql_query=MagicMock(return_value=({}, data))))
            with self.subTest(data=data), self.assertRaises(f.FollowupAbort): f.review_threads(pr)
        data = self.page()
        data["data"]["node"]["reviewThreads"]["pageInfo"] = {"hasNextPage": True, "endCursor": "cursor"}
        second = self.page(11, id="NEXT")
        second["data"]["node"]["reviewThreads"]["pageInfo"] = {"hasNextPage": True, "endCursor": "cursor"}
        for pages in ([data, data], [data, second]):
            pr = NS(node_id="PR", requester=NS(graphql_query=MagicMock(side_effect=[({}, p) for p in pages])))
            with self.assertRaises(f.FollowupAbort): f.review_threads(pr)


class StandaloneAskAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.head = "a" * 40
        self.base = "b" * 40
        self.repo = NS(full_name="pipelab-org/pipelock", owner=NS(type="Organization", login="pipelab-org"))
        self.pr = NS(
            number=7, state="open",
            head=NS(sha=self.head, repo=NS(full_name="pipelab-org/pipelock", fork=False)),
            base=NS(sha=self.base, repo=NS(full_name="pipelab-org/pipelock")),
        )

    def test_line_ask_admits_new_diff_comment_and_refuses_resolve(self):
        raw = {
            "id": 91, "body": "/Ask is this race-safe?", "in_reply_to_id": None,
            "pull_request_review_id": 50, "commit_id": self.head, "original_commit_id": self.head,
            "path": "auth.py", "created_at": "2026-12-26T10:00:00Z", "updated_at": "2026-12-26T10:00:00Z",
            "pull_request_url": "https://api.github.com/repos/pipelab-org/pipelock/pulls/7",
            "user": {"id": 42, "login": "alice", "type": "User"},
        }
        live = NS(id=91, body=raw["body"], path="auth.py", user=NS(**raw["user"]), raw_data=raw)
        self.pr.get_review_comment = lambda cid: live
        event = {"action": "created", "comment": raw, "pull_request": {"number": 7},
                 "repository": {"full_name": "pipelab-org/pipelock"}}
        env = {"GITHUB_EVENT_NAME": "pull_request_review_comment", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_ACTOR": "alice", "GITHUB_TRIGGERING_ACTOR": "alice",
               "GITHUB_ACTOR_ID": "42", "GITHUB_REPOSITORY": "pipelab-org/pipelock"}
        self.assertEqual("line_ask", f.reply_event_mode(event, env))
        self.assertIs(live, f.admit_reply(event, env, self.repo, self.pr, lambda org, login: True))
        # Non-member rejected.
        with self.assertRaises(f.FollowupAbort):
            f.admit_reply(event, env, self.repo, self.pr, lambda org, login: False)
        # /resolve on a non-bot new diff line is refused.
        raw_res = dict(raw, body="/resolve")
        live_res = NS(id=91, body="/resolve", path="auth.py", user=NS(**raw["user"]), raw_data=raw_res)
        self.pr.get_review_comment = lambda cid: live_res
        with self.assertRaises(f.FollowupAbort):
            f.admit_reply(dict(event, comment=raw_res), env, self.repo, self.pr, lambda org, login: True)

    def test_pr_ask_admits_issue_comment_on_pr_and_refuses_non_ask(self):
        raw = {
            "id": 92, "body": "/ask does this keep v3.9 config compatibility?",
            "issue_url": "https://api.github.com/repos/pipelab-org/pipelock/issues/7",
            "created_at": "2026-12-26T10:00:00Z", "updated_at": "2026-12-26T10:00:00Z",
            "user": {"id": 42, "login": "alice", "type": "User"},
        }
        live = NS(id=92, body=raw["body"], user=NS(**raw["user"]), raw_data=raw)
        self.pr.get_issue_comment = lambda cid: live
        event = {"action": "created", "comment": raw,
                 "issue": {"number": 7, "pull_request": {"url": "https://api.github.com/repos/pipelab-org/pipelock/pulls/7"}},
                 "repository": {"full_name": "pipelab-org/pipelock"}}
        env = {"GITHUB_EVENT_NAME": "issue_comment", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_ACTOR": "alice", "GITHUB_TRIGGERING_ACTOR": "alice",
               "GITHUB_ACTOR_ID": "42", "GITHUB_REPOSITORY": "pipelab-org/pipelock"}
        self.assertEqual("pr_ask", f.reply_event_mode(event, env))
        self.assertIs(live, f.admit_reply(event, env, self.repo, self.pr, lambda org, login: True))
        with patch.object(live, "raw_data", dict(raw, issue_url=None)):
            with self.assertRaises(f.FollowupAbort):
                f.admit_reply(event, env, self.repo, self.pr, lambda org, login: True)
        # Plain issue (not a PR) is refused.
        with self.assertRaises(f.FollowupAbort):
            f.admit_reply(dict(event, issue={"number": 7}), env, self.repo, self.pr, lambda org, login: True)
        # /resolve at PR level is refused.
        raw_res = dict(raw, body="/resolve")
        live_res = NS(id=92, body="/resolve", user=NS(**raw["user"]), raw_data=raw_res)
        self.pr.get_issue_comment = lambda cid: live_res
        with self.assertRaises(f.FollowupAbort):
            f.admit_reply(dict(event, comment=raw_res), env, self.repo, self.pr, lambda org, login: True)


if __name__ == "__main__":
    unittest.main()
