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


class LiveE2EProofGuardrailTests(unittest.TestCase):
    def test_refuses_without_api_key_or_local_config_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_cli = Path(tmp) / "fake-claude"
            fake_cli.write_text("#!/bin/sh\necho '2.1.358 (Claude Code)'\n", encoding="utf-8")
            fake_cli.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(SystemExit) as ctx:
                    proof.run_live_proof(str(fake_cli), use_local_config=False, depth="default")
            self.assertIn("ANTHROPIC_API_KEY", str(ctx.exception))
            self.assertIn("--use-local-claude-config", str(ctx.exception))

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
