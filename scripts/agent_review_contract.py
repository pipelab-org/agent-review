#!/usr/bin/env python3
# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate callers and repository profiles as bounded data, never executable code."""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import re
import stat
import tomllib

# Same limit and no-symlink reader as the existing review caller contract.
MAX_DATA_BYTES = 65536
LOCAL_CALL = "./.github/workflows/agent-review-reusable.yaml"
REMOTE_CALL = "pipelab-org/agent-review/.github/workflows/agent-review-reusable.yaml@"
EXPECTED_CALLER = r"""name: Agentic review

on:
  # Commands run on the default branch; inline replies have independent admission.
  issue_comment: # zizmor: ignore[dangerous-triggers]
    types: [created]
  pull_request_review_comment: # zizmor: ignore[dangerous-triggers]
    types: [created]

permissions: {}

jobs:
  acknowledge:
    if: >-
      (github.event_name == 'issue_comment' &&
      github.event.action == 'created' &&
      github.actor == 'luckyPipewrench' &&
      github.actor_id == '142104046' &&
      github.run_attempt == '1' &&
      github.triggering_actor == 'luckyPipewrench' &&
      github.event.comment.user.login == 'luckyPipewrench' &&
      github.event.comment.user.id == 142104046 &&
      github.event.comment.user.type == 'User' &&
      github.event.comment.author_association == 'MEMBER' &&
      github.event.issue.pull_request &&
      contains(fromJSON('["/review","/review deep","/review codex","/review codex deep"]'), github.event.comment.body))
    permissions:
      actions: read
      contents: read
      issues: write
      pull-requests: write
    uses: ./.github/workflows/agent-review-reusable.yaml
    with:
      progress_only: true
  admit-reply:
    if: >-
      !cancelled() &&
      (
      (github.event_name == 'issue_comment' &&
      github.event.action == 'created' &&
      github.run_attempt == '1' &&
      github.actor == github.event.comment.user.login &&
      github.triggering_actor == github.actor &&
      github.event.comment.user.type == 'User' &&
      github.event.issue.pull_request &&
      startsWith(github.event.comment.body, '/ask')) ||
      (github.event_name == 'pull_request_review_comment' &&
      github.event.action == 'created' &&
      github.run_attempt == '1' &&
      github.actor == github.event.comment.user.login &&
      github.triggering_actor == github.actor &&
      github.event.comment.user.type == 'User' &&
      (startsWith(github.event.comment.body, '/ask') ||
      startsWith(github.event.comment.body, '/resolve')))
      )
    runs-on: ubuntu-latest
    timeout-minutes: 5
    permissions:
      contents: read
      pull-requests: read
    outputs:
      admitted: ${{ steps.reply-actor.outputs.admitted }}
    steps:
    - name: Resolve trusted shared source before checkout
      id: reply-source
      env:
        GITHUB_TOKEN: ${{ github.token }}
        GITHUB_EVENT_NAME: ${{ github.event_name }}
        GITHUB_WORKFLOW_SHA: ${{ github.workflow_sha }}
        REVIEWER_CALL: ./.github/workflows/agent-review-reusable.yaml
      run: |
        python3 - <<'PY'
        import json
        import os
        import re
        import urllib.parse
        import urllib.request


        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                # A 302 can name a different host. urllib copies Authorization onto it.
                return None


        def main():
            call = os.environ["REVIEWER_CALL"]
            local = "./.github/workflows/" + "agent-review-reusable.yaml"
            if call == local:
                if os.environ["GITHUB_REPOSITORY"] != "pipelab-org/agent-review":
                    raise ValueError("Local caller is only valid in pipelab-org/agent-review")
                event = os.environ["GITHUB_EVENT_NAME"]
                # issue_comment runs the workflow file from the default branch.
                # GITHUB_WORKFLOW_SHA is that file's commit and can differ from the
                # event SHA. pull_request_review_comment loads the merge workflow, so
                # its workflow SHA is the merge commit and executable source stays the
                # default branch. This step does not make a modified caller trusted;
                # the later exact caller check still compares the loaded definition.
                # https://docs.github.com/en/actions/reference/workflows-and-actions/variables
                # https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target
                if event == "issue_comment":
                    sha = os.environ["GITHUB_WORKFLOW_SHA"]
                elif event == "pull_request_review_comment":
                    sha = default_branch_sha()
                else:
                    raise ValueError("Unsupported reply event")
            else:
                match = re.fullmatch(
                    r"pipelab-org/agent-review/\.github/workflows/agent-review-reusable\.yaml@([0-9a-f]{40})",
                    call,
                )
                if not match:
                    raise ValueError("Invalid pinned reviewer source")
                sha = match.group(1)
            if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
                raise ValueError("Invalid trusted source")
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
                stream.write(f"reviewer_sha={sha}\n")


        def default_branch_sha():
            root = "https://api.github.com/repos/pipelab-org/agent-review"

            def read(url):
                if url != root and not url.startswith(root + "/"):
                    raise ValueError("Untrusted source URL")
                request = urllib.request.Request(url, headers={
                    "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
                    "Accept": "application/vnd.github+json"})
                opener = urllib.request.build_opener(_NoRedirect)
                with opener.open(request, timeout=30) as response:
                    if response.geturl() != url:
                        raise ValueError("Untrusted source redirect")
                    return json.load(response)

            branch = read(root)["default_branch"]
            if not isinstance(branch, str) or not branch:
                raise ValueError("Invalid default branch")
            return read(root + "/commits/" + urllib.parse.quote(branch, safe=""))["sha"]


        try:
            main()
        except Exception:
            raise SystemExit("Trusted reply source unavailable; no repository code executed") from None
        PY
    - name: Check out immutable agent-review source
      uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
      with:
        repository: pipelab-org/agent-review
        ref: ${{ steps.reply-source.outputs.reviewer_sha }}
        path: trusted-agent-review
        persist-credentials: 'false'
    - name: Set up the Python version the pinned dependencies were hashed for
      uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0
      with:
        python-version: '3.12'
    - name: Install pinned engine dependencies
      run: pip install --require-hashes -r trusted-agent-review/.github/requirements-runtime.txt
    - name: Admit reply actor before entering the per-PR queue
      id: reply-actor
      env:
        GITHUB_TOKEN: ${{ github.token }}
        GITHUB_REPOSITORY: ${{ github.repository }}
        PR_NUMBER: ${{ github.event.pull_request.number || github.event.issue.number }}
        ORG_MEMBERS_TOKEN: ${{ secrets.ORG_MEMBERS_TOKEN }}
      run: python trusted-agent-review/scripts/review_jobs.py admit-reply-queue
  review:
    needs: [acknowledge, admit-reply]
    if: >-
      !cancelled() &&
      (
      (github.event_name == 'issue_comment' &&
      github.event.action == 'created' &&
      github.actor == 'luckyPipewrench' &&
      github.actor_id == '142104046' &&
      github.run_attempt == '1' &&
      github.triggering_actor == 'luckyPipewrench' &&
      github.event.comment.user.login == 'luckyPipewrench' &&
      github.event.comment.user.id == 142104046 &&
      github.event.comment.user.type == 'User' &&
      github.event.comment.author_association == 'MEMBER' &&
      github.event.issue.pull_request &&
      contains(fromJSON('["/review","/review deep","/review codex","/review codex deep"]'), github.event.comment.body)) ||
      (needs.admit-reply.result == 'success' &&
      needs.admit-reply.outputs.admitted == 'true' &&
      (
      (github.event_name == 'issue_comment' &&
      github.event.action == 'created' &&
      github.run_attempt == '1' &&
      github.actor == github.event.comment.user.login &&
      github.triggering_actor == github.actor &&
      github.event.comment.user.type == 'User' &&
      github.event.issue.pull_request &&
      startsWith(github.event.comment.body, '/ask')) ||
      (github.event_name == 'pull_request_review_comment' &&
      github.event.action == 'created' &&
      github.run_attempt == '1' &&
      github.actor == github.event.comment.user.login &&
      github.triggering_actor == github.actor &&
      github.event.comment.user.type == 'User' &&
      (startsWith(github.event.comment.body, '/ask') ||
      startsWith(github.event.comment.body, '/resolve')))
      ))
      )
    permissions:
      actions: read
      contents: read
      issues: write
      pull-requests: write
    uses: ./.github/workflows/agent-review-reusable.yaml
    secrets:
      ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
      ANTHROPIC_API_KEY_2: ${{ secrets.ANTHROPIC_API_KEY_2 }}
      OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      ORG_MEMBERS_TOKEN: ${{ secrets.ORG_MEMBERS_TOKEN }}
      AGENT_REVIEW_LEARNINGS_APP_ID: ${{ secrets.AGENT_REVIEW_LEARNINGS_APP_ID }}
      AGENT_REVIEW_LEARNINGS_APP_KEY: ${{ secrets.AGENT_REVIEW_LEARNINGS_APP_KEY }}
  cancelled:
    needs: [acknowledge, review]
    if: >-
      cancelled() &&
      (github.event_name == 'issue_comment' &&
      github.event.action == 'created' &&
      github.actor == 'luckyPipewrench' &&
      github.actor_id == '142104046' &&
      github.run_attempt == '1' &&
      github.triggering_actor == 'luckyPipewrench' &&
      github.event.comment.user.login == 'luckyPipewrench' &&
      github.event.comment.user.id == 142104046 &&
      github.event.comment.user.type == 'User' &&
      github.event.comment.author_association == 'MEMBER' &&
      github.event.issue.pull_request &&
      contains(fromJSON('["/review","/review deep","/review codex","/review codex deep"]'), github.event.comment.body))
    permissions:
      actions: read
      contents: read
      issues: write
      pull-requests: write
    uses: ./.github/workflows/agent-review-reusable.yaml
    with:
      progress_only: true
      progress_cancelled: true
"""


def source_lines(text):
    """Count LF-delimited source lines, accepting CRLF without an extra EOF line."""
    if not text:
        return []
    return text.replace("\r\n", "\n").removesuffix("\n").split("\n")


def read_data(path):
    """Read bounded UTF-8 data without following any path-component symlink."""
    path = pathlib.Path(path)
    if ".." in path.parts:
        raise ValueError("review data path must not traverse parents")
    parts = path.parts[1:] if path.is_absolute() else path.parts
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor if path.is_absolute() else ".", directory_flags)
    try:
        for part in parts[:-1]:
            child = os.open(part, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_DATA_BYTES:
                raise ValueError("review data must be a bounded regular file")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(MAX_DATA_BYTES + 1)
            if len(data) > MAX_DATA_BYTES:
                raise ValueError("review data exceeds the data limit")
            return data.decode("utf-8")
        finally:
            os.close(fd)
    finally:
        os.close(directory)


def validate_caller(path, source_sha, *, allow_local=False):
    """The trusted validator's source pin is authority, never the proposed pin."""
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        raise ValueError("reviewer source must be a full immutable SHA")
    validate_caller_text(read_data(path), source_sha, allow_local=allow_local)
    return source_sha


def validate_caller_text(text, source_sha, *, allow_local=False):
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        raise ValueError("reviewer source must be a full immutable SHA")
    expected = EXPECTED_CALLER.replace(LOCAL_CALL, REMOTE_CALL + source_sha + " # main")
    if text != expected and not (allow_local and text == EXPECTED_CALLER):
        raise ValueError("caller differs from the trusted maintainer-gated definition")
    return source_sha


def validate_caller_ref(workflow_ref, repository):
    """Bind the validated file to the caller GitHub actually loaded.

    A called workflow's github context belongs to its caller, so workflow_ref
    names the running caller file rather than a same-commit decoy.
    https://docs.github.com/en/actions/reference/workflows-and-actions/reusing-workflow-configurations#github-context
    """
    if not (isinstance(repository, str) and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)):
        raise ValueError("caller repository identity is invalid")
    # issue_comment loads the caller from a branch. Git permits "@" in file
    # names, so a ref containing "@" could hide a path like agent-review.yaml@x.
    prefix = f"{repository}/.github/workflows/agent-review.yaml@refs/heads/"
    expected = re.escape(prefix) + r"[^@\s]+"
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request_review_comment":
        expected = re.escape(f"{repository}/.github/workflows/agent-review.yaml@refs/pull/") + r"[1-9][0-9]*/merge"
    if not (isinstance(workflow_ref, str) and re.fullmatch(expected, workflow_ref)):
        raise ValueError("running caller is not the validated caller file")


def load_profile(path):
    """The initial profile API permits only instructions and explicit exclusions."""
    raw = read_data(path)
    data = tomllib.loads(raw)
    if (set(data) != {"review", "ignore"}
            or not isinstance(data["review"], dict)
            or not isinstance(data["ignore"], dict)
            or set(data["review"]) != {"instructions"}
            or set(data["ignore"]) != {"glob"}):
        raise ValueError("profile permits only review.instructions and ignore.glob")
    instructions, globs = data["review"]["instructions"], data["ignore"]["glob"]
    if (not isinstance(instructions, str) or not instructions.strip()
            or not isinstance(globs, list)
            or any(not isinstance(g, str) or not g for g in globs)):
        raise ValueError("profile instructions and exclusions have invalid types or values")
    return data, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def resolve_reply_policy(source_sha):
    # Review-comment events load a PR merge ref. Its caller is read only as data;
    # executable source stays pinned, and profiles come from immutable default.
    # https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request_review_comment
    from github import Auth, Github
    repository = os.environ["GITHUB_REPOSITORY"]
    validate_caller_ref(os.environ.get("CALLER_WORKFLOW_REF"), repository)
    repo = Github(auth=Auth.Token(os.environ.pop("GITHUB_TOKEN"))).get_repo(repository)
    loaded = os.environ["CALLER_WORKFLOW_SHA"]
    if not re.fullmatch(r"[0-9a-f]{40}", loaded):
        raise ValueError("invalid loaded caller")
    allow_local = repository == "pipelab-org/agent-review"
    validate_caller_text(repo.get_contents(".github/workflows/agent-review.yaml", ref=loaded).decoded_content.decode(),
                         source_sha, allow_local=allow_local)
    sha = repo.get_branch(repo.default_branch).commit.sha
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("invalid default branch")
    validate_caller_text(repo.get_contents(".github/workflows/agent-review.yaml", ref=sha).decoded_content.decode(),
                         source_sha, allow_local=allow_local)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        stream.write(f"sha={sha}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path)
    parser.add_argument("--resolve-reply-policy", action="store_true")
    parser.add_argument("--source-sha", required=True)
    args = parser.parse_args()
    try:
        if args.resolve_reply_policy:
            resolve_reply_policy(args.source_sha)
            return
        if args.root is None:
            raise ValueError("missing root")
        validate_caller_ref(os.environ.get("CALLER_WORKFLOW_REF"), os.environ.get("GITHUB_REPOSITORY"))
        validate_caller(args.root / ".github/workflows/agent-review.yaml", args.source_sha,
                        allow_local=os.environ.get("GITHUB_REPOSITORY") == "pipelab-org/agent-review")
        load_profile(args.root / ".github/agent-review.toml")
    except Exception:
        # Paths and parser messages can contain proposed content. Fixed output only.
        parser.exit(1, "Invalid review caller or profile\n")
    print("Review caller and profile contract passed")


if __name__ == "__main__":
    main()
