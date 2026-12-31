# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline guardrail tests for scripts/live_e2e_proof.py (never calls a live provider)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import live_e2e_proof as proof
from scripts.test_review_engine import finding, receipt


class LiveE2EProofGuardrailTests(unittest.TestCase):
    def test_refuses_without_api_key_before_running_cli(self):
        env = {key: value for key, value in os.environ.items() if key != "ANTHROPIC_API_KEY"}
        with patch.dict(os.environ, env, clear=True), patch.object(proof.subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, "ANTHROPIC_API_KEY"):
                proof.run_live_proof("unused-claude", depth="default")
        run.assert_not_called()

    def test_refuses_wrong_cli_version_before_creating_fixture(self):
        with patch.dict(os.environ, ANTHROPIC_API_KEY="fixture-only"), \
                patch.object(proof.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="2.1.1 (Claude Code)")) as run, \
                patch.object(proof, "_make_fixture_repo") as fixture:
            with self.assertRaisesRegex(SystemExit, "Install pinned Claude Code"):
                proof.run_live_proof("unused-claude", depth="default")
        run.assert_called_once()
        self.assertNotIn("ANTHROPIC_API_KEY", run.call_args.kwargs["env"])
        fixture.assert_not_called()

    def test_local_publication_requires_a_thread_and_uses_only_fixture_inputs(self):
        def model_result(policy, bundle, strategy, head, **kwargs):
            self.assertNotIn("REVIEW_LEARNINGS_DIR", os.environ)
            self.assertNotIn("GITHUB_OUTPUT", os.environ)
            self.assertNotIn("GIT_DIR", os.environ)
            result_receipt = dict(receipt(strategy), model=policy["model"], files_opened=["auth.py"])
            return {"output": {"findings": findings, "questions": []}, "receipt": result_receipt}

        workflows = proof.ROOT / ".github/workflows"
        for workflow in workflows.glob("*.yaml"):
            for line in workflow.read_text().splitlines():
                if "npm install --global @anthropic-ai/claude-code@" in line:
                    self.assertIn(f"@anthropic-ai/claude-code@{proof.PINNED_CLAUDE_VERSION}", line)

        with tempfile.TemporaryDirectory() as tmp:
            fake_cli = Path(tmp) / "fake-claude"
            fake_cli.write_text(f"#!/bin/sh\necho '{proof.PINNED_CLAUDE_VERSION} (Claude Code)'\n", encoding="utf-8")
            fake_cli.chmod(0o755)
            foreign_output = Path(tmp) / "output"
            with patch.dict(os.environ, ANTHROPIC_API_KEY="fixture-only", REVIEW_LEARNINGS_DIR=tmp,
                            GITHUB_OUTPUT=str(foreign_output), GIT_DIR=str(Path(tmp) / "absent")), \
                    patch.object(proof.engine, "run_claude", side_effect=model_result):
                findings = [finding(path="auth.py", line=7, end_line=7)]
                dest = Path(tmp) / "comments"
                report = proof.run_live_proof(str(fake_cli), depth="default", save_comments=dest)
                self.assertTrue(report["comments_saved"])
                self.assertTrue(list(dest.glob("*.md")))
                with patch.object(proof, "_make_fixture_repo") as fixture:
                    for existing in (dest, fake_cli):
                        with self.assertRaisesRegex(SystemExit, "new, writable"):
                            proof.run_live_proof(str(fake_cli), depth="default", save_comments=existing)
                    fixture.assert_not_called()

                original_write = Path.write_text

                def fail_export(path, *args, **kwargs):
                    if path.parent == Path(tmp) / "failed":
                        raise OSError("disk full")
                    return original_write(path, *args, **kwargs)

                with patch.object(Path, "write_text", fail_export), patch.object(proof.sys, "stderr"):
                    report = proof.run_live_proof(str(fake_cli), depth="default", save_comments=Path(tmp) / "failed")
                self.assertFalse(report["comments_saved"])
                self.assertEqual(report["inline_threads"], 1)
                self.assertTrue(report["reconstruct_root_ok"])
                self.assertTrue(report["status_updated_in_place"])
                self.assertFalse(foreign_output.exists())

                findings = []
                with self.assertRaisesRegex(SystemExit, "published review threads do not match"):
                    proof.run_live_proof(str(fake_cli), depth="default")

    def test_fixture_repo_creates_clean_base_and_head_with_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, base_sha, head_sha = proof._make_fixture_repo(Path(tmp))
            self.assertEqual(len(base_sha), 40)
            self.assertEqual(len(head_sha), 40)
            self.assertNotEqual(base_sha, head_sha)
            diff = subprocess.run(
                ["git", "-C", str(repo), "diff", "--name-only", base_sha, head_sha],
                check=True, text=True, capture_output=True,
            ).stdout.strip().splitlines()
            self.assertEqual(diff, ["auth.py"])
            self.assertTrue((repo / "handler.py").is_file())


if __name__ == "__main__":
    unittest.main()
