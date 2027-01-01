# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0

"""Immutable completion evidence, commit scopes, and inline reply admission.

Publisher contracts:
https://docs.github.com/en/rest/actions/workflow-runs#get-a-workflow-run
https://docs.github.com/en/rest/actions/artifacts#download-an-artifact
https://github.com/actions/upload-artifact#v4---whats-new
https://docs.github.com/en/rest/pulls/comments
https://docs.github.com/en/rest/orgs/members#get-organization-membership-for-a-user
https://docs.github.com/en/rest/commits/commits#compare-two-commits

The result/artifact schema below is this repository's v2 completion contract,
which extends v1; old records never admit a reply or an incremental scope.

Version 3 keeps the same bounded root in the summary comment and the artifact's
completion.json, but moves the lists that grow with the review (findings, roots,
receipts, continuation comments) into digest-chained pages next to it. Why a new
version: v2 carried those lists inline, and the 65,536-byte MAX_DATA_BYTES bound that
GitHub's comment limit and the profile reader's defensive read share cannot be raised
or ignored, so a review with many sections could never record its complete evidence.
A reader that only checks coverage needs the root (every v2 coverage field is unchanged;
`findings`, `roots` and `receipt` are replaced by one `evidence` object) and may ignore
the pages; a consumer that lists findings or roots loads and verifies them with
`assemble`. Version 2 records stay valid under their original rules.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import time
import zipfile
from urllib.parse import urlparse

if __package__:
    from .agent_review_contract import MAX_DATA_BYTES
    from . import review_reliability as reliability, review_learnings as learnings
else:
    from agent_review_contract import MAX_DATA_BYTES
    import review_reliability as reliability
    import review_learnings as learnings


class FollowupAbort(Exception):
    """Fail closed before suppressing review or publishing an unbound reply."""


# Lists that live in v3 pages, never in the bounded root.
BULK = ("findings", "roots", "receipt", "continuations")
PAGE_NAME = "pages/{:06d}.part"
CONTINUATION = "<!-- agent-review-continuation:v1 run={run} page={page} -->"
ASK = "/ask"
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
DEFAULT_QUESTION = "Re-check this finding against the head checkout."


def reply_command(body):
    """Return ("resolve", "") or ("ask", question) for an inline reply, else (None, "").

    Only these two commands do anything; any other reply text is ignored, so a
    plain reply never starts a paid answer. Both match ASCII case-insensitively
    and must be the first characters of the reply, matching GitHub Actions'
    OrdinalIgnoreCase startsWith gate. Only trailing whitespace is ignored.
    """
    text = body.rstrip() if isinstance(body, str) else ""
    lower = text.translate(ASCII_LOWER)
    if lower == "/resolve":
        return "resolve", ""
    if lower == ASK or (lower.startswith(ASK) and text[len(ASK)].isspace()):
        return "ask", text[len(ASK):].strip() or DEFAULT_QUESTION
    return None, ""


# GitHub account identity: GET /users/github-actions%5Bbot%5D (2026-10-18).
BOT = {"login": "github-actions[bot]", "id": 41898282, "type": "Bot"}
JOSH = {"login": "luckyPipewrench", "id": 142104046, "type": "User"}
SHA = r"[0-9a-f]{40}"
DIGEST = r"[0-9a-f]{64}"
STATUS = re.compile(rf"<!-- agent-review-status:v1 state=success key=({DIGEST}) summary=([1-9][0-9]*) digest=({DIGEST}) -->")
RESULT = re.compile(r"<!-- agent-review-result:v1 ([A-Za-z0-9+/=]+) -->")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def strict_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate field")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique)


def identity(user, expected):
    return all(getattr(user, key, None) == value for key, value in expected.items())


def positive(value):
    return type(value) is int and value > 0


def full_sha(value):
    return isinstance(value, str) and re.fullmatch(SHA, value) is not None


def context(settings, repository, number, head, base, source, profile_sha, profile_hash, config_hash, depth):
    return {"repository": repository, "number": int(number), "head": head, "base": base,
            "reviewer": source, "profile_sha": profile_sha, "profile_hash": profile_hash,
            "common_config": config_hash, "depth": depth,
            "models": [settings.config.model, *settings.config.fallback_models]}


def same_policy(old, current, *, ownership=False):
    # Thread ownership ignores optional context. Coverage compares file content
    # and eligible entries; the learnings commit remains provenance only.
    ignored = {"head", "learnings"}
    if (not ownership and ("learnings" in old or "learnings" in current)
            and (not learnings.valid_identity(old.get("learnings"))
                 or not learnings.valid_identity(current.get("learnings"))
                 or old["learnings"]["digest"] != current["learnings"]["digest"])):
        return False
    return (set(old) == set(current)
            and all(old[key] == current[key] for key in current if key not in ignored))


def valid_findings(findings):
    if not isinstance(findings, list):
        return False
    for finding in findings:
        if (not isinstance(finding, dict)
                or set(finding) != {"path", "line", "end_line", "title", "body"}
                or any(not isinstance(finding[k], str) or not finding[k].strip() for k in ("path", "title", "body"))):
            return False
        if finding["path"] == "unknown" and finding["line"] is None and finding["end_line"] is None:
            continue
        if not positive(finding["line"]) or not positive(finding["end_line"]) or finding["end_line"] < finding["line"]:
            return False
    return True


def valid_roots(roots, ctx):
    if not isinstance(roots, list):
        return False
    seen = set()
    for root in roots:
        if (not isinstance(root, dict) or set(root) != {"id", "review_id", "digest", "path", "commit"}
                or not positive(root["id"]) or root["id"] in seen or not positive(root["review_id"])
                or not isinstance(root["digest"], str) or not re.fullmatch(DIGEST, root["digest"])
                or not isinstance(root["path"], str) or not root["path"] or root["commit"] != ctx["head"]):
            return False
        seen.add(root["id"])
    return True


def valid_evidence(evidence):
    return (isinstance(evidence, dict) and set(evidence) == {"pages", "bytes", "chain"}
            and positive(evidence["pages"]) and positive(evidence["bytes"])
            and evidence["pages"] == -(-evidence["bytes"] // MAX_DATA_BYTES)
            and isinstance(evidence["chain"], str) and re.fullmatch(DIGEST, evidence["chain"]) is not None)


def valid_continuations(entries):
    if not isinstance(entries, list):
        return False
    seen = set()
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {"id", "digest"}
                or not positive(entry["id"]) or entry["id"] in seen
                or not isinstance(entry["digest"], str) or not re.fullmatch(DIGEST, entry["digest"])):
            return False
        seen.add(entry["id"])
    return True


def intact_continuations(record, comments):
    """Every page of the published summary must still be visible and unchanged."""
    entries = record.get("continuations")
    if not valid_continuations(entries):
        return False
    for number, entry in enumerate(entries, 1):
        comment = comments.get(entry["id"])
        marker = CONTINUATION.format(run=record["run_id"], page=number)
        if (comment is None or not identity(comment.user, BOT) or not isinstance(comment.body, str)
                or comment.body.split("\n", 1)[0] != marker or digest(comment.body) != entry["digest"]):
            return False
    return True


def parse_record(comment, comments):
    """Validate both structured content and its independently published summary.

    A v2 record is complete. A v3 record is its bounded root: the lists it names in
    `evidence` are verified separately by `assemble`.
    """
    if not identity(comment.user, BOT) or not positive(comment.id) or not isinstance(comment.body, str):
        return None
    status = STATUS.fullmatch(comment.body.split("\n", 1)[0])
    results = RESULT.findall(comment.body)
    if not status or len(results) != 1:
        return None
    try:
        raw = base64.b64decode(results[0], validate=True)
        if len(raw) > MAX_DATA_BYTES:
            return None
        record = strict_json(raw)
        if "digest" in record:
            return None
        record["digest"] = status[3]
        ctx = record["context"]
        summary = comments.get(record["summary"])
        version = record["version"]
        if (type(version) is not int or version not in (2, 3)
                or type(record["number"]) is not int
                or type(ctx["number"]) is not int or not positive(ctx["number"])
                or not all(full_sha(ctx[k]) for k in ("base", "head", "reviewer", "profile_sha"))
                or not all(isinstance(ctx[k], str) and re.fullmatch(DIGEST, ctx[k]) for k in ("profile_hash", "common_config"))
                or ("learnings" in ctx and not learnings.valid_identity(ctx["learnings"]))
                or ctx["depth"] not in ("default", "deep", "codex", "codex-deep")
                or not isinstance(ctx["models"], list) or not ctx["models"]
                or any(not isinstance(m, str) or not m for m in ctx["models"])
                or not isinstance(ctx["repository"], str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", ctx["repository"])
                or not positive(record["summary"]) or not positive(record["run_id"])
                or record["key"] != hashlib.sha256(json.dumps(ctx, sort_keys=True).encode()).hexdigest()
                or tuple(status.groups()) != (record["key"], str(record["summary"]), record["digest"])
                or summary is None or not identity(summary.user, BOT)
                or not isinstance(summary.body, str) or digest(summary.body) != record["digest"]
                or RESULT.findall(summary.body) != results
                or any(record[k] != ctx[k] for k in ("repository", "number", "base", "head", "depth"))):
            return None
        if version == 2:
            if not valid_findings(record["findings"]) or not valid_roots(record["roots"], ctx):
                return None
        elif any(k in record for k in BULK) or not valid_evidence(record["evidence"]):
            return None
        scope = record["scope"]
        if (set(scope) != {"kind", "from", "to", "parent", "full_head"}
                or scope["kind"] not in ("full", "incremental", "unchanged")
                or not full_sha(scope["from"]) or scope["to"] != ctx["head"]
                or type(scope["full_head"]) is not bool
                or (scope["kind"] == "full" and (scope["parent"] is not None or scope["from"] != ctx["base"] or not scope["full_head"]))
                or (scope["kind"] != "full" and (not positive(scope["parent"]) or scope["full_head"]))
                or (scope["kind"] == "unchanged" and scope["from"] != scope["to"])
                or (scope["kind"] == "incremental" and scope["from"] == scope["to"])):
            return None
        return record
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def record_root(record):
    """The bounded part of a record: itself for v2, without the paged lists for v3."""
    if record.get("version") == 3:
        return {k: v for k, v in record.items() if k not in BULK}
    return record


def page_chain(pages):
    """Order-sensitive digest over the pages: each step binds the previous chain and one page."""
    chain = b""
    for page in pages:
        chain = hashlib.sha256(chain + hashlib.sha256(page).digest()).digest()
    return chain.hex()


def paged(evidence):
    """Split a complete evidence record into its bounded v3 root and its canonical pages.

    The pages cut the canonical JSON of the lists into MAX_DATA_BYTES pieces, every page
    full except the last, so a given review has exactly one valid paging.
    """
    raw = canonical({k: evidence[k] for k in BULK}).encode()
    pages = [raw[i:i + MAX_DATA_BYTES] for i in range(0, len(raw), MAX_DATA_BYTES)]
    root = {k: v for k, v in evidence.items() if k not in BULK}
    root.update(version=3, evidence={"pages": len(pages), "bytes": len(raw), "chain": page_chain(pages)})
    return root, pages


def assemble(root, pages):
    """Verify every page against the root and return the complete record.

    Rejects a missing, extra, reordered, resized, altered or non-canonical page, and any
    list that is malformed once assembled.
    """
    info = root.get("evidence") if isinstance(root, dict) else None
    if (not isinstance(root, dict) or root.get("version") != 3 or not valid_evidence(info)
            or not isinstance(pages, list)
            or len(pages) != info["pages"] or any(not isinstance(p, bytes) for p in pages)
            or any(len(p) != MAX_DATA_BYTES for p in pages[:-1]) or not 0 < len(pages[-1]) <= MAX_DATA_BYTES
            or sum(len(p) for p in pages) != info["bytes"] or page_chain(pages) != info["chain"]):
        raise FollowupAbort("Completion evidence pages do not match their root")
    try:
        bulk = strict_json(b"".join(pages).decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        raise FollowupAbort("Completion evidence pages are not valid JSON") from None
    if (not isinstance(bulk, dict) or set(bulk) != set(BULK) or not valid_findings(bulk["findings"])
            or not valid_roots(bulk["roots"], root["context"]) or not isinstance(bulk["receipt"], dict)
            or not valid_continuations(bulk["continuations"])):
        raise FollowupAbort("Completion evidence pages are malformed")
    return {**root, **bulk}


def trusted_run(run, record):
    """A bot comment is not run provenance. Require the immutable run artifact."""
    data = getattr(run, "raw_data", None)
    return (isinstance(data, dict) and data.get("status") == "completed" and data.get("conclusion") == "success"
            and _run_identity(data, record))


def active_confirmation(run, record):
    """Readback is confined to the original active attempt. It never grants coverage."""
    data = getattr(run, "raw_data", None)
    # conclusion is present and null on an active run. GitHub's workflow run
    # schema allows a null head repository; that shape is not this attempt.
    return (isinstance(data, dict) and data.get("status") == "in_progress"
            and "conclusion" in data and data["conclusion"] is None
            and _run_identity(data, record))


def _named(value):
    return value.get("full_name") if isinstance(value, dict) else None


def _is_josh(value):
    return isinstance(value, dict) and all(value.get(key) == expected for key, expected in JOSH.items())


def _run_identity(data, record):
    ctx = record.get("context") if isinstance(record, dict) else None
    if not isinstance(data, dict) or not isinstance(ctx, dict):
        return False
    refs = data.get("referenced_workflows", [])
    repository = ctx.get("repository")
    profile_sha = ctx.get("profile_sha")
    reviewer = ctx.get("reviewer")
    return (positive(data.get("id")) and data.get("id") == record.get("run_id")
            and positive(data.get("run_attempt")) and data.get("run_attempt") == 1
            and data.get("event") == "issue_comment"
            and data.get("path") == ".github/workflows/agent-review.yaml"
            and isinstance(profile_sha, str) and data.get("head_sha") == profile_sha
            and isinstance(repository, str) and repository
            and _named(data.get("repository")) == repository
            and _named(data.get("head_repository")) == repository
            and _is_josh(data.get("actor")) and _is_josh(data.get("triggering_actor"))
            and isinstance(reviewer, str) and isinstance(refs, list) and any(
                isinstance(ref, dict) and isinstance(ref.get("path"), str)
                and ref["path"].startswith("pipelab-org/agent-review/.github/workflows/agent-review-reusable.yaml@")
                and ref.get("sha") == reviewer for ref in refs))


# Seconds of socket inactivity allowed per artifact request. GitHub ends any REST
# request after 10 seconds of processing (docs.github.com/en/rest/using-the-rest-api/
# troubleshooting-the-rest-api); twice that leaves transfer headroom for the bounded
# completion archive and keeps a stalled download from consuming the inference budget.
ARTIFACT_TIMEOUT = 20

# Transient HTTP statuses during freshly uploaded artifact visibility lag (404)
# or transient backend/gateway errors (500, 502, 503, 504). Never include auth,
# permission, gone, throttle, non-retryable 5xx (e.g. 501), or integrity errors.
TRANSIENT_SERVER_STATUSES = frozenset({500, 502, 503, 504})
TRANSIENT_ARTIFACT_STATUSES = frozenset({404, *TRANSIENT_SERVER_STATUSES})


def _transient_server_status(error):
    status = getattr(error, "status", getattr(error, "code", None))
    return status if type(status) is int and status in TRANSIENT_SERVER_STATUSES else None


def _retry_transient_server(fn, *, delays=(0, 1, 2)):
    """Retry idempotent reads on transient 5xx responses within the shared wait budget."""
    last = None
    for delay in delays:
        if delay:
            if not reliability.OBSERVER.budget.reserve(delay):
                raise last
            time.sleep(delay)
        try:
            return fn()
        except Exception as error:
            if _transient_server_status(error) is None:
                raise
            last = error
    raise last


class TransientArtifactError(FollowupAbort):
    """Temporary artifact availability failure safe for bounded read-only retry."""

    def __init__(self, message="Completion artifact unavailable", status=None):
        super().__init__(message)
        self.status = status


def _is_retryable_transport_error(error):
    """Retry only timeouts, dropped connections, and truncated bodies, never deterministic URL/request errors."""
    try:
        import requests
    except ImportError:
        return True
    return not isinstance(error, requests.RequestException) or isinstance(
        error, (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError))


def _get_once_more(get, *args, **kwargs):
    """One retry of a timed-out or dropped request (requests' Timeout and ConnectionError
    are OSError, while deterministic RequestException subclasses such as InvalidURL are not
    retried). A transient stall then costs at most two short waits, not a lost record."""
    try:
        return get(*args, **kwargs)
    except OSError as error:
        if not _is_retryable_transport_error(error):
            raise
        return get(*args, **kwargs)


def download_record(artifact, token, timeout):
    """Follow GitHub's signed archive redirect without forwarding the token.

    Artifacts are zip archives. Only the single bounded regular completion.json
    from the trusted upload is accepted; never extract paths to the filesystem.
    """
    import requests
    endpoint = artifact.archive_download_url
    if not (urlparse(endpoint).scheme == "https" and urlparse(endpoint).netloc == "api.github.com"
            and re.fullmatch(r"/repos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/actions/artifacts/[1-9][0-9]*/zip", urlparse(endpoint).path)):
        raise FollowupAbort("Invalid artifact archive URL")
    response = _get_once_more(requests.get, endpoint, headers={"Authorization": "Bearer " + token,
                            "Accept": "application/vnd.github+json"}, timeout=timeout, allow_redirects=False)
    message = None
    if response.status_code in reliability.THROTTLE_STATUSES:
        try:
            body = response.json()
            message = body.get("message") if isinstance(body, dict) else None
        except ValueError:
            pass
    if response.status_code in reliability.THROTTLE_STATUSES and reliability.classify(
            response.status_code, response.headers, message) in reliability.RATE_CATEGORIES:
        # Retain only the existing classifier's fixed wording, never the response text.
        raise reliability.Throttled(response.status_code, response.headers,
                                    reliability.message_kind(message))
    if response.status_code != 302:
        if type(response.status_code) is int and response.status_code in TRANSIENT_ARTIFACT_STATUSES:
            raise TransientArtifactError("Completion artifact unavailable", status=response.status_code)
        raise FollowupAbort("Completion artifact unavailable")
    location = response.headers.get("Location", "")
    target = urlparse(location)
    try:
        target.port
    except ValueError:
        raise FollowupAbort("Invalid artifact redirect") from None
    if target.scheme != "https" or not target.hostname or target.username or target.password:
        raise FollowupAbort("Invalid artifact redirect")
    archive = _get_once_more(requests.get, location, timeout=timeout, allow_redirects=False)
    archive_status = getattr(archive, "status_code", None)
    if type(archive_status) is int and archive_status in TRANSIENT_ARTIFACT_STATUSES:
        raise TransientArtifactError("Completion artifact unavailable", status=archive_status)
    archive.raise_for_status()
    if archive_status != 200:
        raise FollowupAbort("Completion artifact unavailable")
    # v4 artifacts cannot be changed after upload. Verify the publisher's digest
    # as well as the run binding; expired or old (digestless) artifacts fail closed.
    expected = artifact.raw_data.get("digest", "")
    if expected != "sha256:" + hashlib.sha256(archive.content).hexdigest():
        raise FollowupAbort("Completion artifact digest mismatch")
    with zipfile.ZipFile(io.BytesIO(archive.content)) as bundle:
        files = {info.filename: info for info in bundle.infolist()}
        root_info = files.get("completion.json")
        if len(files) != len(bundle.infolist()) or root_info is None or root_info.file_size > MAX_DATA_BYTES:
            raise FollowupAbort("Invalid completion artifact contents")
        root = strict_json(bundle.read(root_info))
        if not isinstance(root, dict) or root.get("version") != 3:
            if len(files) != 1:
                raise FollowupAbort("Invalid completion artifact contents")
            return root
        info = root.get("evidence")
        if not valid_evidence(info) or info["pages"] != len(files) - 1:
            raise FollowupAbort("Invalid completion artifact contents")
        names = ["completion.json"] + [PAGE_NAME.format(i + 1) for i in range(info["pages"])]
        if set(files) != set(names) or any(files[name].file_size > MAX_DATA_BYTES for name in names):
            raise FollowupAbort("Invalid completion artifact contents")
        return assemble(root, [bundle.read(files[name]) for name in names[1:]])


def verified_records(repo, pr, current, load_artifact, *, contexts=None, ownership=False):
    try:
        comments = {c.id: c for c in _retry_transient_server(lambda: list(pr.get_issue_comments()))}
    except Exception as error:
        # Optional old proof never prevents a fresh full review, but a rate limit or
        # persistent 5xx outage is not missing proof: paid inference would follow into
        # an unhealthy GitHub and could re-buy an already-covered head.
        if reliability.throttled(error) or _transient_server_status(error) is not None:
            raise
        return {}
    records = {}
    for comment in comments.values():
        record = parse_record(comment, comments)
        if record is None or not any(same_policy(record["context"], ctx, ownership=ownership)
                                     for ctx in (contexts or [current])):
            continue
        try:
            run = _retry_transient_server(lambda run_id=record["run_id"]: repo.get_workflow_run(run_id))
            if not trusted_run(run, record):
                continue
            artifacts = [
                a for a in _retry_transient_server(lambda r=run: list(r.get_artifacts()))
                if a.name == "agent-review-completion" and not a.expired
            ]
            loaded = (_retry_transient_server(lambda art=artifacts[0]: load_artifact(art))
                      if len(artifacts) == 1 else None)
            # A v3 root alone proves coverage but lists nothing; consumers need the verified lists.
            if (not isinstance(loaded, dict) or record_root(loaded) != record
                    or (record["version"] == 3 and (any(key not in loaded for key in BULK)
                                                    or not intact_continuations(loaded, comments)))):
                continue
            records[record["run_id"]] = loaded
        except Exception as error:
            # Missing, stale, malformed, or unavailable proof must never suppress
            # needed review. A throttle or persistent 5xx on a matching-policy record
            # fails closed so reruns do not silently re-buy covered work.
            if reliability.throttled(error) or _transient_server_status(error) is not None:
                raise
            continue
    return records


def compare_ancestor(repo, older, newer):
    comparison = repo.compare(older, newer)
    if (comparison.base_commit.sha != older or comparison.merge_base_commit.sha != older
            or comparison.status not in ("ahead", "identical")):
        raise FollowupAbort("Commit ancestry could not be verified")
    return comparison


def scope_for(repo, current, records):
    """Verify every link back to a full review; never infer a time-based anchor."""
    valid = {}
    if records:
        try:
            current_compare = repo.compare(current["base"], current["head"])
            if current_compare.base_commit.sha != current["base"] or not full_sha(current_compare.merge_base_commit.sha):
                raise FollowupAbort("Invalid current base relationship")
            merge_base = current_compare.merge_base_commit.sha
        except Exception as error:
            if reliability.throttled(error):
                raise
            records = {}
    pending = dict(records)
    while pending:
        progressed = False
        for run_id, record in list(pending.items()):
            scope = record["scope"]
            parent = valid.get(scope["parent"])
            if scope["kind"] != "full" and parent is None:
                continue
            try:
                if scope["kind"] == "full":
                    # A full review covers a PR merge-base diff. Pin that
                    # relationship even when the current base is ahead of it.
                    comparison = repo.compare(current["base"], record["head"])
                    if comparison.base_commit.sha != current["base"] or comparison.merge_base_commit.sha != merge_base:
                        raise FollowupAbort("Base relationship unavailable")
                else:
                    if scope["from"] != parent["head"]:
                        raise FollowupAbort("Broken completion chain")
                    compare_ancestor(repo, scope["from"], record["head"])
                compare_ancestor(repo, record["head"], current["head"])
                valid[run_id] = record
            except Exception as error:
                if reliability.throttled(error):
                    raise
            del pending[run_id]
            progressed = True
        if not progressed:
            break
    if not valid:
        return {"kind": "full", "from": current["base"], "to": current["head"], "parent": None, "full_head": True}
    # Immutable ancestry, not dates, determines the latest reviewed head. A
    # divergent set is unsafe; incomparable candidates fall back to full review.
    candidates = list(valid.values())
    newest = candidates[0]
    try:
        for candidate in candidates[1:]:
            if newest["head"] == candidate["head"]:
                continue
            try:
                compare_ancestor(repo, newest["head"], candidate["head"])
                newest = candidate
            except Exception as error:
                if reliability.throttled(error):
                    raise
                compare_ancestor(repo, candidate["head"], newest["head"])
    except Exception as error:
        if reliability.throttled(error):
            raise
        return {"kind": "full", "from": current["base"], "to": current["head"], "parent": None, "full_head": True}
    return {"kind": "unchanged" if newest["head"] == current["head"] else "incremental",
            "from": newest["head"], "to": current["head"], "parent": newest["run_id"], "full_head": False}


def reply_event_mode(event, env):
    """Classify an admitted question/reply event as 'thread', 'line_ask', or 'pr_ask'."""
    name = env.get("GITHUB_EVENT_NAME")
    comment = event.get("comment", {}) if isinstance(event, dict) else {}
    if name == "pull_request_review_comment":
        if positive(comment.get("in_reply_to_id")):
            return "thread"
        if comment.get("in_reply_to_id") is None:
            return "line_ask"
    elif name == "issue_comment" and isinstance(event, dict) and event.get("issue", {}).get("pull_request"):
        return "pr_ask"
    raise FollowupAbort("Reply event is ineligible")


def admit_reply(event, env, repo, pr, membership):
    """Re-fetch the created comment and bind every event field before inference.

    Supports three surfaces with identical org-member admission:
    - 'thread': inline reply on a bot finding thread (/ask or /resolve)
    - 'line_ask': new inline diff comment with in_reply_to_id=None (/ask only)
    - 'pr_ask': top-level PR issue comment (/ask only)
    """
    mode = reply_event_mode(event, env)
    comment = event.get("comment", {})
    user = comment.get("user", {})
    number = (event.get("issue", {}).get("number") if mode == "pr_ask"
              else event.get("pull_request", {}).get("number"))
    if not (event.get("action") == "created"
            and env.get("GITHUB_RUN_ATTEMPT") == "1" and env.get("GITHUB_ACTOR") == user.get("login")
            and env.get("GITHUB_TRIGGERING_ACTOR") == user.get("login")
            and env.get("GITHUB_ACTOR_ID") == str(user.get("id")) and user.get("type") == "User"
            and positive(user.get("id")) and positive(comment.get("id")) and positive(number)
            and repo.full_name == env.get("GITHUB_REPOSITORY") == event.get("repository", {}).get("full_name")
            and pr.number == number and pr.state == "open"
            and pr.head.repo is not None and pr.head.repo.full_name == repo.full_name
            and pr.head.repo.fork is False and pr.base.repo.full_name == repo.full_name):
        raise FollowupAbort("Reply event is ineligible")
    updated = comment.get("updated_at")
    if mode == "pr_ask":
        live = pr.get_issue_comment(comment["id"])
        fields = ("id", "body", "created_at")
        # The REST get-comment route is repository-wide; bind its issue URL to the admitted PR.
        issue_url = f"https://api.github.com/repos/{repo.full_name}/issues/{number}"
        if (live.raw_data.get("issue_url") != issue_url
                or not identity(live.user, {k: user.get(k) for k in ("id", "login", "type")})
                or any(live.raw_data.get(k) != comment.get(k) for k in fields)
                or not isinstance(comment.get("created_at"), str) or not comment["created_at"]
                or not isinstance(updated, str) or not updated
                or not isinstance(live.body, str) or not live.body.strip()
                or reply_command(live.body)[0] != "ask"):
            raise FollowupAbort("Reply event changed or is not a PR /ask command")
    else:
        live = pr.get_review_comment(comment["id"])
        # Explicit field equality catches edited and stale/mismatched event payloads.
        # GitHub can store updated_at one second after created_at on a reply that
        # was not edited. Public cli/cli pull 14673 comments 4295607645 and
        # 4295608262 are on that pull's head, with commit_id == original_commit_id,
        # and updated_at one second after created_at. An edit is a mismatch of
        # body, creation time, commits, path, or thread ids against the created
        # event. updated_at is not that signal.
        fields = ("id", "body", "in_reply_to_id", "pull_request_review_id", "commit_id",
                  "original_commit_id", "path", "created_at", "pull_request_url")
        if (not identity(live.user, {k: user.get(k) for k in ("id", "login", "type")})
                or any(live.raw_data.get(k) != comment.get(k) for k in fields)
                or not isinstance(comment.get("created_at"), str) or not comment["created_at"]
                or not isinstance(updated, str) or not updated
                or not isinstance(live.body, str) or not live.body.strip()
                or (mode == "thread" and not positive(comment.get("in_reply_to_id")))
                or (mode == "line_ask" and (comment.get("in_reply_to_id") is not None
                                            or reply_command(live.body)[0] != "ask"))
                or not full_sha(comment.get("commit_id"))
                or not full_sha(comment.get("original_commit_id"))
                or comment.get("pull_request_url") != f"https://api.github.com/repos/{repo.full_name}/pulls/{number}"):
            raise FollowupAbort("Reply event changed or is not an inline reply")
    if not all(user.get(k) == v for k, v in JOSH.items()):
        if (repo.owner.type != "Organization" or not membership(repo.owner.login, user["login"])):
            raise FollowupAbort("Reply author is not a current organization member")
    return live


def owned_root(pr, live, records):
    root_id = live.raw_data["in_reply_to_id"]
    root = pr.get_review_comment(root_id)
    verify_root(pr, root, records, path=live.path)
    return root


def verify_root(pr, root, records, *, path=None, reviews=None):
    """Bind immutable original commit, never GitHub's movable commit_id.

    Source: https://docs.github.com/en/graphql/reference/pulls#object-pullrequestreviewcomment
    originalCommit identifies the original commit; REST calls it original_commit_id.
    """
    for record in records.values():
        for entry in record["roots"]:
            if entry["id"] != root.id:
                continue
            review_id = entry["review_id"]
            if reviews is None:
                review = pr.get_review(review_id)
            else:
                if review_id not in reviews:
                    reviews[review_id] = pr.get_review(review_id)
                review = reviews[review_id]
            if (identity(root.user, BOT) and identity(review.user, BOT)
                    and root.raw_data.get("in_reply_to_id") is None
                    and root.raw_data.get("pull_request_review_id") == entry["review_id"]
                    and root.raw_data.get("original_commit_id") == entry["commit"] == record["head"]
                    and root.path == entry["path"] and (path is None or path == root.path)
                    and digest(root.body) == entry["digest"]
                    and review.commit_id == entry["commit"] and review.state == "COMMENTED"):
                return record, entry
    raise FollowupAbort("Inline root has no verified workflow provenance")


def reply_marker(trigger, root):
    return f"<!-- agent-review-reply:v1 trigger={trigger} root={root} -->"


def verification_marker(root, head):
    # Source: docs/agent-review.md thread verification publication contract.
    return f"<!-- agent-review-verified:v1 root={root} head={head} -->"


def resolution_marker(root):
    # Source: docs/agent-review.md inline reply contract. Records a resolution
    # attempt, not a success claim; later automatic checks leave it to a person.
    return f"<!-- agent-review-resolved:v1 root={root} -->"


def model_text(text):
    # Source: docs/agent-review.md publisher marker contract. Model-controlled
    # HTML comments cannot supply publisher state, even inside a code fence.
    return text.replace("<!--", "&lt;!--")


def listed_comments(pr):
    # PyGithub 2.10.0 CompletableGithubObject.raw_data calls _completeIfNeeded,
    # even for populated list entries. Read the received REST fields without I/O.
    # https://github.com/PyGithub/PyGithub/blob/v2.10.0/github/GithubObject.py
    return [comment._rawData for comment in pr.get_review_comments()]


def thread_snapshot(pr, thread_id, root_id):
    """Refresh state and comments of one thread, never the PR-wide comment list.

    Sources: https://docs.github.com/en/graphql/reference/pulls#object-pullrequestreviewthread
    https://docs.github.com/en/graphql/guides/using-pagination-in-the-graphql-api
    first:100 uses the published maximum connection page size.
    """
    query = """query($id: ID!, $cursor: String) {
      node(id: $id) { ... on PullRequestReviewThread {
        id isResolved isOutdated
        comments(first: 100, after: $cursor) {
          nodes { databaseId }
          pageInfo { hasNextPage endCursor }
        }
      } }
    }"""
    cursor, seen, ids = None, set(), []
    while True:
        _, data = pr.requester.graphql_query(query, {"id": thread_id, "cursor": cursor})
        if data.get("errors"):
            raise FollowupAbort("Review thread state unavailable")
        thread = data["data"]["node"]
        if (thread["id"] != thread_id or type(thread["isResolved"]) is not bool
                or type(thread["isOutdated"]) is not bool):
            raise FollowupAbort("Review thread state unavailable")
        for comment in thread["comments"]["nodes"]:
            value = comment["databaseId"]
            if not positive(value) or value in ids:
                raise FollowupAbort("Review thread comments unavailable")
            ids.append(value)
        page = thread["comments"]["pageInfo"]
        if page["hasNextPage"] is False:
            break
        cursor = page["endCursor"]
        if page["hasNextPage"] is not True or not isinstance(cursor, str) or not cursor or cursor in seen:
            raise FollowupAbort("Review thread pagination unavailable")
        seen.add(cursor)
    if not ids or ids[0] != root_id:
        raise FollowupAbort("Review thread root changed")
    # These GETs are confined to the target's own comments. raw_data completes
    # each target once; unrelated list entries never cause completion requests.
    return ({k: thread[k] for k in ("id", "isResolved", "isOutdated")},
            [pr.get_review_comment(value).raw_data for value in ids])


def review_threads(pr):
    """Map GraphQL thread IDs to their first (root) REST comment ID.

    Sources: https://docs.github.com/en/graphql/reference/pulls#object-pullrequestreviewthread
    https://docs.github.com/en/graphql/guides/using-pagination-in-the-graphql-api
    Connections allow at most 100 nodes per page. first:1 selects only the root;
    all replies are read through the existing paginated REST comment API.
    """
    query = """query($id: ID!, $cursor: String) {
      node(id: $id) { ... on PullRequest {
        reviewThreads(first: 100, after: $cursor) {
          nodes { id isResolved isOutdated comments(first: 1) { nodes { databaseId } } }
          pageInfo { hasNextPage endCursor }
        }
      } }
    }"""
    result, cursor, seen = {}, None, set()
    while True:
        _, data = pr.requester.graphql_query(query, {"id": pr.node_id, "cursor": cursor})
        if data.get("errors"):
            raise FollowupAbort("Review thread state unavailable")
        connection = data["data"]["node"]["reviewThreads"]
        for thread in connection["nodes"]:
            roots = thread["comments"]["nodes"]
            if (not isinstance(thread["id"], str) or not thread["id"]
                    or type(thread["isResolved"]) is not bool or type(thread["isOutdated"]) is not bool
                    or len(roots) != 1 or not positive(roots[0]["databaseId"])
                    or roots[0]["databaseId"] in result):
                raise FollowupAbort("Review thread state unavailable")
            result[roots[0]["databaseId"]] = {k: thread[k] for k in ("id", "isResolved", "isOutdated")}
        page = connection["pageInfo"]
        if page["hasNextPage"] is False:
            return result
        cursor = page["endCursor"]
        if page["hasNextPage"] is not True or not isinstance(cursor, str) or not cursor or cursor in seen:
            raise FollowupAbort("Review thread pagination unavailable")
        seen.add(cursor)


def resolve_thread(pr, thread):
    # Source: https://docs.github.com/en/graphql/reference/pulls#mutation-resolvereviewthread
    _, result = pr.requester.graphql_named_mutation(
        "resolveReviewThread", {"threadId": thread}, "thread { id isResolved }")
    if (result.get("thread", {}).get("id") != thread
            or result["thread"].get("isResolved") is not True):
        raise FollowupAbort("Review thread resolution could not be verified")


def write_completion(path, evidence):
    """Write the bounded root to `path` and its pages beside it, as one uploadable directory."""
    from pathlib import Path
    root, pages = paged(evidence)
    raw = canonical(root)
    if len(raw.encode()) > MAX_DATA_BYTES:
        raise FollowupAbort("Completion evidence exceeds the existing data budget")
    target = Path(path)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    for number, page in enumerate(pages, 1):
        page_path = target.parent / PAGE_NAME.format(number)
        page_path.parent.mkdir(mode=0o700, exist_ok=True)
        page_path.write_bytes(page)
        page_path.chmod(0o600)
    target.write_text(raw, encoding="utf-8")
    target.chmod(0o600)
