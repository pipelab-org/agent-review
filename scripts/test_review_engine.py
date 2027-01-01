# Copyright 2026 Pipelock contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline provider, Git coverage, malformed response and receipt regressions."""
import copy
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import review_engine as e, review_jobs as jobs

# TEST FIXTURE LIMITS ONLY. These numbers are not production operator policy.
POLICY = {"model": "anthropic/claude-sonnet-5-5", "reasoning_effort": "medium",
          "max_turns": 10, "max_budget_usd": 5.0, "max_model_tokens": 90000,
          "max_output_tokens": 16000, "ai_timeout": 300,
          "provider": "claude", "passes": ["bundle", "callers"]}
BUNDLE = {"files": [{"path": "src/app.py", "deleted": False, "content": "full"}], "instructions": "Review correctness.",
          "sections": [{"id": 0, "segments": [], "sha256": "0" * 64}], "root": "1" * 64,
          "learnings": {"bytes": 0}}


EMPTY = dict(BUNDLE, files=[])


def receipt(strategy="bundle"):
    return {"provider": "claude", "model": POLICY["model"], "strategy": strategy,
            "status": "complete", "turns": 3, "files_opened": ["src/app.py"],
            "usage": {"input_tokens": 100, "output_tokens": 20}, "cost_usd": 0.01}


def finding(**kwargs):
    return {"path": "src/app.py", "line": 1, "end_line": 1, "title": "Missing state transfer",
            "mechanism": "Resolved state is not copied", "trigger": "A reload after resolving a local value",
            "consequence": "The existing value is lost", "repair": "Preserve the resolved value",
            "severity": "major", "confidence": "high", "evidence": [], **kwargs}


def record(strategy="bundle", findings=()):
    """One engine-derived invocation record for the single-section BUNDLE."""
    return {"kind": "section", "section": 0, "section_sha256": BUNDLE["sections"][0]["sha256"],
            "manifest_root": BUNDLE["root"], "schema": "output", "prompt_sha256": "a" * 64, "prompt_bytes": 10,
            "learnings_bytes": 0, "ledger": None, "questions_shown": 0, "questions_omitted": 0,
            "receipt": receipt(strategy), "output": {"findings": list(findings), "questions": []}}


def result(findings=()):
    return e.combine_results(POLICY, [(strategy, [record(strategy, findings)]) for strategy in POLICY["passes"]])


def transcript():
    return [{"type": "assistant", "message": {"model": "claude-sonnet-5-5", "content": [
                {"type": "tool_use", "id": "read-1", "name": "Read", "input": {"file_path": "src/app.py"}}]}},
            {"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "read-1", "is_error": False, "content": "source"}]}},
            {"type": "result", "subtype": "success", "is_error": False, "num_turns": 3,
             "structured_output": {"findings": []}, "usage": {"input_tokens": 100, "output_tokens": 20},
             "total_cost_usd": 0.01, "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 100}}}]


class PolicyTests(unittest.TestCase):
    def data(self):
        return {"config": {k: POLICY[k] for k in ("max_model_tokens", "max_output_tokens", "ai_timeout")},
                "review_depth": {d: {**{k: POLICY[k] for k in ("model", "reasoning_effort", "max_turns", "max_budget_usd")}}
                                 for d in e.DEPTHS}}

    def test_missing_and_invalid_caps_name_exact_key_for_every_depth(self):
        for depth in e.DEPTHS:
            for bad in (None, 0, -1, True, "10", float("nan"), float("inf")):
                data = self.data()
                if bad is None:
                    data["review_depth"][depth].pop("max_turns")
                else:
                    data["review_depth"][depth]["max_turns"] = bad
                with self.subTest(depth=depth, key="max_turns", value=bad), self.assertRaisesRegex(
                        e.ReviewAbort, "review_depth." + depth + ".max_turns"):
                    e.policy(depth, data)
            # Omitting max_budget_usd is valid and resolves to None (no per-pass USD cap).
            omitted = self.data()
            omitted["review_depth"][depth].pop("max_budget_usd")
            self.assertIsNone(e.policy(depth, omitted)["max_budget_usd"])
            # Any explicit invalid max_budget_usd still fails closed with its exact key.
            for bad in (None, 0, -1, True, "10", float("nan"), float("inf")):
                data = self.data()
                data["review_depth"][depth]["max_budget_usd"] = bad
                with self.subTest(depth=depth, key="max_budget_usd", value=bad), self.assertRaisesRegex(
                        e.ReviewAbort, "review_depth." + depth + ".max_budget_usd"):
                    e.policy(depth, data)
        data = self.data()
        data["review_depth"]["default"]["max_budget_usd"] = 10**1000
        with self.assertRaisesRegex(e.ReviewAbort, "review_depth.default.max_budget_usd"):
            e.policy("default", data)
        data = self.data()
        data["review_depth"]["default"]["max_turns"] = 1.5
        with self.assertRaisesRegex(e.ReviewAbort, "max_turns"):
            e.policy("default", data)

    def test_shipped_configuration_sets_approved_limits_and_code_has_no_defaults(self):
        import tomllib
        shipped = tomllib.loads(e.CONFIG.read_text())
        # Owner approved 2026-11-14: 80 turns for every depth; 2026-12-25: omit per-pass USD caps by default.
        for depth in e.DEPTHS:
            table = shipped["review_depth"][depth]
            self.assertEqual(80, table["max_turns"])
            self.assertNotIn("max_budget_usd", table)
            resolved = e.policy(depth)
            self.assertEqual(80, resolved["max_turns"])
            self.assertIsNone(resolved["max_budget_usd"])
            stripped = self.data()
            del stripped["review_depth"][depth]["max_turns"]
            with self.assertRaisesRegex(e.ReviewAbort, "review_depth." + depth + ".max_turns"):
                e.policy(depth, stripped)
            self.assertEqual(e.DEPTHS[depth][1], tuple(e.policy(depth, self.data())["passes"]))
        self.assertEqual("codex", e.policy("codex", self.data())["provider"])
        self.assertEqual("codex", e.policy("codex-deep", self.data())["provider"])
        # Every shipped Codex model has a sourced price, so no shipped depth fails closed on cost.
        for depth in ("codex", "codex-deep"):
            self.assertIn(shipped["review_depth"][depth]["model"], e.CODEX_PRICES)

    def test_depth_allowance_overrides_shared_input_allowance(self):
        # Shipped: Claude depths take the larger allowance, Codex depths keep the shared 272000.
        shipped = {depth: e.policy(depth)["max_model_tokens"] for depth in e.DEPTHS}
        self.assertEqual({"default": 960_000, "deep": 960_000, "codex": 272_000, "codex-deep": 272_000}, shipped)
        data = self.data()
        data["config"]["max_model_tokens"] = 272_000
        data["review_depth"]["default"]["max_model_tokens"] = 516_000
        self.assertEqual(516_000, e.policy("default", data)["max_model_tokens"])
        self.assertEqual(272_000, e.policy("deep", data)["max_model_tokens"])
        for bad in (0, -1, True, "516000", 1.5, None):
            data["review_depth"]["default"]["max_model_tokens"] = bad
            with self.subTest(value=bad), self.assertRaisesRegex(
                    e.ReviewAbort, "review_depth.default.max_model_tokens"):
                e.policy("default", data)
        data["review_depth"]["default"]["max_model_tokens"] = e.CLAUDE_CONTEXT_TOKENS
        self.assertEqual(e.CLAUDE_CONTEXT_TOKENS, e.policy("default", data)["max_model_tokens"])
        data["review_depth"]["default"]["max_model_tokens"] = e.CLAUDE_CONTEXT_TOKENS + 1
        with self.assertRaisesRegex(e.ReviewAbort, "Claude context window"):
            e.policy("default", data)
        data["review_depth"]["default"]["max_model_tokens"] = data["config"]["max_output_tokens"]
        with self.assertRaisesRegex(e.ReviewAbort, "max_output_tokens below"):
            e.policy("default", data)
        # A raised Codex depth still fails before inference instead of billing long-context rates.
        data = self.data()
        data["review_depth"]["codex"]["max_model_tokens"] = 516_000
        data["review_depth"]["codex"]["model"] = "gpt-6.1-terra"
        settings = e.policy("codex", data)
        with self.assertRaisesRegex(e.ReviewAbort, "short-context"):
            e.codex_command(settings, Path("/head"), Path("/home"), Path("/schema"), Path("/out"), Path("/action"))

    def test_documented_allowances_match_shipped_policy(self):
        expected = {depth: e.policy(depth)["max_budget_usd"] for depth in e.DEPTHS}
        capped = {depth: amount for depth, amount in expected.items() if amount is not None}
        for path in ("README.md", "docs/agent-review.md"):
            with self.subTest(path=path):
                text = (e.ROOT / path).read_text()
                entries = re.findall(
                    r"\bUSD (\d+(?:\.\d+)?) per (default|deep|codex|codex-deep) pass\b", text)
                self.assertEqual(len(capped), len(entries), "Document each capped depth's allowance once")
                self.assertEqual(capped, {depth: float(amount) for amount, depth in entries})
                if not capped:
                    self.assertIn("omits `max_budget_usd`", text)

    def test_system_prompt_guides_suggestion_object_and_credentials_fallback_is_thread_safe(self):
        import threading
        self.assertIn("set suggestion to", e.SYSTEM)
        self.assertIn("otherwise set suggestion to null", e.SYSTEM)
        events = [
            {"type": "system", "subtype": "init"},
            {"type": "assistant", "error": "billing_error", "is_api_error_message": True, "api_error_status": 400,
             "message": {"content": [{"type": "text", "text": "low credit"}],
                         "usage": {"input_tokens": 0, "output_tokens": 0,
                                   "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}},
            {"type": "result", "is_error": True, "terminal_reason": "api_error", "api_error_status": 400,
             "num_turns": 1, "modelUsage": {}, "total_cost_usd": 0,
             "usage": {"input_tokens": 0, "output_tokens": 0,
                       "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}},
        ]
        stdout = "\n".join(json.dumps(ev) for ev in events)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "prim", "ANTHROPIC_API_KEY_2": "sec"}):
            creds = e.ClaudeCredentials()
            _, used1 = creds.acquire_environment(POLICY)
            _, used2 = creds.acquire_environment(POLICY)
            self.assertFalse(used1 or used2)
            barrier = threading.Barrier(2, timeout=5)
            results = []
            def worker(used):
                barrier.wait()
                results.append(creds.fallback(stdout, from_secondary=used))
            t1 = threading.Thread(target=worker, args=(used1,))
            t2 = threading.Thread(target=worker, args=(used2,))
            t1.start(); t2.start(); t1.join(); t2.join()
            self.assertEqual([True, True], results)
            self.assertTrue(creds.using_secondary)
            # After secondary is used, a secondary billing refusal never loops.
            self.assertFalse(creds.fallback(stdout, from_secondary=True))
            self.assertFalse(creds.fallback(stdout))
            # Even if one peer finishes on secondary first, a slower in-flight primary peer follows once.
            creds.mark_started()
            self.assertTrue(creds.fallback(stdout, from_secondary=False))
            self.assertFalse(creds.fallback(stdout, from_secondary=True))
            # Once primary itself has produced model output, billing fallback is closed.
            primary_started = e.ClaudeCredentials()
            primary_started.mark_started()
            self.assertFalse(primary_started.fallback(stdout, from_secondary=False))

    def test_command_routing_is_exact(self):
        for command, depth in (("/review", "default"), ("/review deep", "deep"), ("/review codex", "codex"),
                               ("/review codex deep", "codex-deep")):
            self.assertEqual(depth, jobs.command_depth(command))
        for bad in ("/review ", "/Review", "/review codex extra", "/review codex deep ", "/review deep codex",
                    "/review\n", "", None):
            with self.assertRaises(e.ReviewAbort):
                jobs.command_depth(bad)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        (self.root / "app.py").write_text("old\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True).strip()

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "fixture head")
        return self.git("rev-parse", "HEAD")

    def bundle(self, settings=POLICY, **kwargs):
        return e.build_bundle(self.root, self.git("rev-parse", "HEAD"), self.base, settings, **kwargs)

    def patch(self, bundle, index=0):
        return bundle.store.patch(index).read_text()

    def test_merge_base_excludes_base_only_changes_and_includes_full_head_content(self):
        self.git("switch", "-qc", "head")
        (self.root / "app.py").write_text("changed\n")
        head = self.commit()
        self.git("switch", "-q", "main")
        (self.root / "only-base.py").write_text("not in head\n")
        base = self.commit()
        self.git("switch", "-q", "head")
        bundle = e.build_bundle(self.root, head, base, POLICY)
        self.assertEqual(self.base, bundle["merge_base"])
        self.assertEqual(["app.py"], [f["path"] for f in bundle["files"]])
        self.assertEqual("full", bundle["files"][0]["content"])
        self.assertEqual("changed\n", bundle.store.content(0).read_text())

    def test_large_file_keeps_all_changed_regions_with_git_context(self):
        lines = [f"line {i}" for i in range(5000)]
        (self.root / "app.py").write_text("\n".join(lines) + "\n")
        self.base = self.commit()
        lines[40], lines[4500] = "new first", "new last"
        (self.root / "app.py").write_text("\n".join(lines) + "\n")
        self.commit()
        limited = dict(POLICY, max_model_tokens=14000, max_output_tokens=1000)  # fixture operator budget
        bundle = self.bundle(limited)
        self.assertEqual("regions", bundle["files"][0]["content"])
        patch = self.patch(bundle)
        self.assertEqual(2, patch.count("\n@@ "))
        self.assertIn("+new first", patch)
        self.assertIn("+new last", patch)

    def test_operator_instructions_count_toward_the_bundle_allowance(self):
        lines = [f"line {i}" for i in range(3000)]
        (self.root / "app.py").write_text("\n".join(lines) + "\n")
        self.base = self.commit()
        lines[1500] = "changed"
        (self.root / "app.py").write_text("\n".join(lines) + "\n")
        self.commit()
        limited = dict(POLICY, max_model_tokens=40000, max_output_tokens=1000)  # fixture operator budget
        self.assertEqual("full", self.bundle(limited)["files"][0]["content"])
        instructions = "Check every guard. " * 500
        bundle = self.bundle(limited, instructions=instructions)
        # Instructions that no longer leave room for the whole file demote it to regions,
        # and every prompt the passes send then fits instead of failing at launch.
        self.assertEqual("regions", bundle["files"][0]["content"])
        available = limited["max_model_tokens"] - limited["max_output_tokens"]
        for prompt in (e.claude_prompt(bundle, "bundle"), e.claude_prompt(bundle, "callers"), e.codex_prompt(bundle)):
            self.assertLessEqual(e.token_bound(prompt + json.dumps(e.OUTPUT_SCHEMA)), available)

    def test_each_pass_gets_its_own_focus_and_codex_gets_both(self):
        (self.root / "app.py").write_text("changed\n")
        self.commit()
        bundle = self.bundle()
        first, second, codex = e.claude_prompt(bundle, "bundle"), e.claude_prompt(bundle, "callers"), e.codex_prompt(bundle)
        self.assertIn(e.BOUNDARY_FOCUS, first)
        self.assertNotIn(e.LIFECYCLE_FOCUS, first)
        # Single-pass Claude (callers) and Codex both carry boundary and lifecycle focuses.
        self.assertIn(e.BOUNDARY_FOCUS, second)
        self.assertIn(e.LIFECYCLE_FOCUS, second)
        self.assertIn(e.BOUNDARY_FOCUS, codex)
        self.assertIn(e.LIFECYCLE_FOCUS, codex)

    def test_prompts_state_the_schema_findings_cap(self):
        (self.root / "app.py").write_text("changed\n")
        self.commit()
        bundle = self.bundle()
        cap = f"Return at most {e.MAX_FINDINGS} findings"
        self.assertEqual(e.MAX_FINDINGS, e.OUTPUT_SCHEMA["properties"]["findings"]["maxItems"])
        for prompt in (e.claude_prompt(bundle, "bundle"), e.claude_prompt(bundle, "callers"), e.codex_prompt(bundle)):
            self.assertIn(cap, prompt)

    def test_prompts_carry_operator_instructions_once(self):
        (self.root / "app.py").write_text("changed\n")
        self.commit()
        bundle = self.bundle(instructions="UNIQUE-OPERATOR-CRITERIA")
        for prompt in (e.claude_prompt(bundle, "bundle"), e.claude_prompt(bundle, "callers"), e.codex_prompt(bundle)):
            self.assertEqual(1, prompt.count("UNIQUE-OPERATOR-CRITERIA"))
            self.assertIn("Operator review criteria:", prompt)

    def test_operator_criteria_do_not_expand_incremental_review_range(self):
        (self.root / "app.py").write_text("changed\n")
        self.commit()
        bundle = self.bundle(instructions="Check repeated invoice amounts.")
        bundle["base"] = "a" * 40
        bundle["merge_base"] = "b" * 40
        bundle["from"] = "c" * 40
        for prompt in (e.claude_prompt(bundle, "bundle"), e.claude_prompt(bundle, "callers"),
                       e.codex_prompt(bundle)):
            self.assertIn("from bundle 'from' to 'head'", prompt)
            self.assertNotIn("at base and head", prompt)
            self.assertIn("before and after the reviewed patch", prompt)
            self.assertIn("do not authorize reporting an unchanged pre-existing defect", prompt)
            self.assertIn("unless this patch introduces a new failure", prompt)
            self.assertIn('"from": "' + "c" * 40 + '"', prompt)
            self.assertEqual(1, prompt.count("Check repeated invoice amounts."))

    def test_framing_that_alone_exceeds_the_allowance_is_incomplete_not_clean(self):
        (self.root / "app.py").write_text("new content " * 1000)
        self.commit()
        with self.assertRaisesRegex(e.ReviewAbort, "incomplete"):
            self.bundle(dict(POLICY, max_model_tokens=1500, max_output_tokens=1000))

    def test_complete_patch_fits_without_a_duplicate_region_copy(self):
        """The prompt carries every hunk once, within the unchanged allowance."""
        (self.root / "app.py").write_text('changed = "source"\n' * 700)
        self.commit()
        limited = dict(POLICY, max_model_tokens=40_000, max_output_tokens=16_000)
        bundle = self.bundle(limited)
        file = bundle["files"][0]
        self.assertEqual("regions", file["content"])
        expected = e.git(self.root, "diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                         "--unified=3", self.base, bundle["head"], "--", "app.py")
        self.assertEqual(expected, self.patch(bundle))
        self.assertEqual(1, len(bundle["sections"]))
        for prompt in (e.claude_prompt(bundle, "bundle"), e.claude_prompt(bundle, "callers"), e.codex_prompt(bundle)):
            self.assertEqual(1, prompt.count(expected))
            self.assertEqual(700, prompt.count('+changed = "source"\n'))
            self.assertNotIn('"regions":', prompt)
            self.assertLessEqual(e.token_bound(prompt + json.dumps(e.OUTPUT_SCHEMA)), 24_000)

    def test_source_blocks_preserve_utf8_and_cannot_close_their_fence(self):
        """CommonMark fences remain open across source-supplied fence lines."""
        source = 'start\n```\n````text\n"quoted"\\path\t\u96ea\nno final newline'
        (self.root / "app.py").write_text(source)
        self.commit()
        bundle = self.bundle(instructions="UNIQUE-CRITERIA")
        prompt = e.claude_prompt(bundle, "bundle")
        self.assertIn('`````diff\n' + self.patch(bundle) + '`````\n', prompt)
        self.assertIn('`````text\n' + source + '\n`````\n', prompt)
        self.assertIn(f'Full head content ({len(source.encode("utf-8"))} UTF-8 bytes)', prompt)
        self.assertEqual(1, prompt.count("UNIQUE-CRITERIA"))
        self.assertEqual(source, bundle.store.content(0).read_text())

    def test_exclusions_and_deleted_file_are_explicit(self):
        (self.root / "app.py").unlink()
        (self.root / "generated.bin").write_bytes(b"\x00binary")
        self.commit()
        bundle = self.bundle(exclusions=["*.bin"])
        self.assertEqual(["generated.bin"], bundle["exclusions"])
        self.assertTrue(bundle["files"][0]["deleted"])

    def test_directory_file_transitions_cover_each_leaf_once(self):
        node = self.root / "node"
        node.mkdir()
        (node / "child").write_text("child text\n")
        self.base = self.commit()
        (node / "child").unlink()
        node.rmdir()
        node.write_text("leaf text\n")
        (self.root / "app.py").write_text("changed\n")
        head = self.commit()
        for to_directory in (False, True):
            if to_directory:
                self.base = head
                node.unlink()
                node.mkdir()
                (node / "child").write_text("child text\n")
                (self.root / "app.py").write_text("changed again\n")
                self.commit()
            with self.subTest(to_directory=to_directory):
                bundle = self.bundle()
                self.assertEqual(["app.py", "node", "node/child"], [f["path"] for f in bundle["files"]])
                self.assertEqual([False, to_directory, not to_directory], [f["deleted"] for f in bundle["files"]])
                self.assertIn("leaf text", self.patch(bundle, 1))
                self.assertNotIn("child text", self.patch(bundle, 1))
                self.assertIn("child text", self.patch(bundle, 2))
                self.assertEqual(1, self.patch(bundle, 1).count("diff --git "))

    def test_deleted_and_invalid_text_blobs_are_bound_without_hiding_real_text(self):
        (self.root / "retired.dat").write_bytes(b"old\0")
        self.base = self.commit()
        (self.root / "retired.dat").unlink()
        (self.root / "opaque.dat").write_bytes(b"unfinished UTF-8: \xc2")
        (self.root / "notes.wasm").write_text("read this ordinary text\n")
        (self.root / ".gitattributes").write_text("*.wasm -diff\n")
        self.commit()
        bundle = self.bundle()
        opaque, retired = bundle["artifacts"]
        self.assertTrue(opaque["after"]["opaque"])
        self.assertTrue(retired["before"]["opaque"])
        self.assertIsNone(retired["after"])
        self.assertEqual([".gitattributes", "notes.wasm"], [f["path"] for f in bundle["files"]])
        self.assertIn("+read this ordinary text", self.patch(bundle, 1))

    def test_changed_binary_and_symlink_are_not_silent_omissions(self):
        (self.root / "app.py").write_bytes(b"\x00binary")
        self.commit()
        with self.assertRaisesRegex(e.ReviewAbort, "binary"):
            self.bundle()
        (self.root / "app.py").unlink()
        (self.root / "app.py").symlink_to("/etc/passwd")
        self.commit()
        with self.assertRaisesRegex(e.ReviewAbort, "symlinks"):
            self.bundle()

    def test_snapshot_mismatch_and_unsafe_paths_fail_closed(self):
        with self.assertRaisesRegex(e.ReviewAbort, "differs"):
            e.build_bundle(self.root, "f" * 40, self.base, POLICY)
        for path in ("../key", "/etc/passwd", "a/../../b", ".git/config", "a\\b", "-option", "a//b"):
            self.assertFalse(e.safe_path(path), path)
        self.assertTrue(e.safe_path("src/app.py"))

    def test_a_change_over_the_depth_allowance_is_reviewed_in_bounded_sections(self):
        small = dict(POLICY, max_model_tokens=40_000, max_output_tokens=16_000)  # 24,000 available
        # A diff larger than the allowance used to be refused at the Git byte bound.
        (self.root / "app.py").write_text("changed line of source\n" * 2_000)
        head = self.commit()
        bundle = e.build_bundle(self.root, head, self.base, small)
        self.assertGreater(len(bundle["sections"]), 1)
        available = small["max_model_tokens"] - small["max_output_tokens"]
        for section in range(len(bundle["sections"])):
            for provider, strategy in e.PROMPT_KINDS:
                prompt = e.section_prompt(bundle, provider, strategy, section)
                self.assertLessEqual(e.token_bound(prompt) + e.token_bound(json.dumps(e.SECTION_SCHEMA)), available)
        # The same change is one section under the shipped Claude allowance.
        shipped = e.build_bundle(self.root, head, self.base, e.policy("default"))
        self.assertEqual(1, len(shipped["sections"]))
        self.assertEqual(["app.py"], [f["path"] for f in shipped["files"]])

    def test_input_planning_refusals_carry_the_input_limit_reason(self):
        from scripts import review_reliability as reliability
        small = dict(POLICY, max_model_tokens=40_000, max_output_tokens=16_000)
        (self.root / "app.py").write_text("changed line of source\n" * 700)
        head = self.commit()
        with self.assertRaises(e.InputLimitAbort) as planned:
            e.build_bundle(self.root, head, self.base, small, instructions="Required criteria. " * 5_000)
        self.assertIsInstance(planned.exception, e.ReviewAbort)
        self.assertEqual("input_limit", reliability.reason(planned.exception))
        # Other refusals under the same job say nothing about the input limit.
        with self.assertRaises(e.ReviewAbort) as other:
            e.build_bundle(self.root, "f" * 40, self.base, POLICY)
        self.assertNotIsInstance(other.exception, e.InputLimitAbort)
        self.assertIsNone(reliability.reason(other.exception))


class ResultTests(unittest.TestCase):
    def tampered(self, mutate):
        """A result whose recorded outputs and merged findings agree, so only a guard can refuse it."""
        data = result()
        mutate(data)
        data["receipt"]["passes"] = [e.pass_receipt(POLICY, s, data["invocations"][s]) for s in POLICY["passes"]]
        return data

    def test_invalid_finding_schema_is_rejected(self):
        for item in ({"path": "src/app.py"}, finding(line=True), finding(end_line=0),
                     finding(confidence="certain"), finding(severity="blocker"),
                     finding(path="../key"), finding(extra="unknown")):
            data = self.tampered(lambda d, item=item: d["invocations"]["bundle"][0]["output"].update(findings=[item]))
            data["findings"] = [item]
            with self.subTest(item=item), self.assertRaises(e.ReviewAbort):
                e.validate_result(data, POLICY, BUNDLE)

    def test_missing_optional_evidence_defaults_empty_during_inference_but_fails_tampered_artifact(self):
        without_evidence = {k: v for k, v in finding().items() if k != "evidence"}
        parsed = e.validate_final_output({"findings": [without_evidence]})
        self.assertEqual([finding(evidence=[])], parsed["findings"])
        with self.assertRaises(e.ReviewAbort):
            e.validate_schema({"findings": [without_evidence]}, normalize=False)
        tampered = self.tampered(lambda d: d["invocations"]["bundle"][0]["output"].update(findings=[without_evidence]))
        tampered["findings"] = [without_evidence]
        with self.assertRaises(e.ReviewAbort):
            e.validate_result(tampered, POLICY, BUNDLE)

    def test_duplicate_severity_outranks_confidence_in_either_order(self):
        minor = finding(severity="minor", confidence="high")
        critical = finding(severity="critical", confidence="medium")
        for pair in ([minor, critical], [critical, minor]):
            self.assertEqual([critical], e.merge_findings([[item] for item in pair]))

    def test_merge_findings_prefers_higher_severity_at_equal_confidence(self):
        merged = e.merge_findings([[finding(severity="minor", confidence="high")],
                                   [finding(severity="critical", confidence="high")]])
        self.assertEqual("critical", merged[0]["severity"])

    def test_output_schema_file_matches_engine_schema_and_guides_locations(self):
        disk = json.loads((e.ROOT / ".github/review-output.schema.json").read_text())
        self.assertEqual(e.OUTPUT_SCHEMA, disk)
        props = disk["properties"]["findings"]["items"]["properties"]
        self.assertIn("leading ./", props["path"]["description"])
        self.assertIn("1-based", props["line"]["description"])
        self.assertIn(">= line", props["end_line"]["description"])
        # OpenAI Structured Outputs rejects regex lookaheads.
        serialized = json.dumps(disk)
        self.assertNotIn("(?!", serialized)
        self.assertNotIn("(?=", serialized)

    def test_normalize_safe_path_accepts_harmless_dot_slash_and_rejects_unsafe_variants(self):
        for raw, expected in (("src/app.py", "src/app.py"),
                              ("./src/app.py", "src/app.py"),
                              ("././src/app.py", "src/app.py"),
                              ("  ./src/app.py  ", "src/app.py")):
            with self.subTest(raw=raw):
                self.assertEqual(expected, e.normalize_safe_path(raw))
        for bad in ("", "   ", ".", "./", "./.", "../secret.py", "./../secret.py",
                    "/abs/path.py", ".//src/app.py", "./src//app.py", "./src/./app.py",
                    "./.git/config", ".git/HEAD", "./-flag.py", "src\\app.py",
                    "src/app.py\x00", 123, None):
            with self.subTest(bad=bad):
                self.assertIsNone(e.normalize_safe_path(bad))
        with tempfile.TemporaryDirectory() as tmp:
            head = Path(tmp)
            self.assertEqual("src/app.py", e.normalize_safe_path(f"{head}/src/app.py", head=head))
            self.assertEqual("src/app.py", e.normalize_safe_path(f" {head}/./src/app.py", head=head))
            # A checkout prefix delimits the literal Git path, including suffix whitespace.
            (head / "app.py").touch()
            (head / "app.py ").touch()
            output = e.validate_section_output({
                "findings": [finding(path=f"{head}/app.py ")],
                "questions": [{"path": f"{head}/./app.py ", "question": "Check the spaced filename"}],
            }, head=head)
            self.assertEqual("app.py ", e.merge_findings([output["findings"]])[0]["path"])
            self.assertEqual("app.py ", output["questions"][0]["path"])
            for bad in (f"{head}/../escape.py", f"{head}/.git/config", f"{head}2/src/app.py", "/etc/passwd", f"{head}/"):
                with self.subTest(head_bad=bad):
                    self.assertIsNone(e.normalize_safe_path(bad, head=head))
            self.assertIsNone(e.normalize_safe_path("/etc/passwd", head="/"))
            # Persisted artifacts (normalize=False) still reject checkout-prefixed absolute paths.
            with self.assertRaisesRegex(e.ReviewAbort, r"\(unsafe path\)"):
                e.validate_schema({"findings": [finding(path=f"{head}/src/app.py")]}, normalize=False, head=head)

    def test_validate_schema_normalizes_dot_slash_and_names_exact_non_secret_cause(self):
        raw = finding(path="  ./src/app.py  ")
        normalized = e.validate_schema({"findings": [raw]})
        self.assertEqual("src/app.py", normalized[0]["path"])
        # Caller input stays unmutated; persisted artifacts must already hold canonical paths.
        self.assertEqual("  ./src/app.py  ", raw["path"])
        with self.assertRaisesRegex(e.ReviewAbort, r"Invalid finding location or confidence \(unsafe path\)"):
            e.validate_schema({"findings": [finding(path="./src/app.py")]}, normalize=False)
        cases = (
            (finding(path="../secret/token.go", title="PRIVATE_TITLE"), r"\(unsafe path\)"),
            (finding(path=""), r"\(unsafe path\)"),
            (finding(path="   "), r"\(unsafe path\)"),
            (finding(path=None), r"\(unsafe path\)"),
            (finding(path="./.git/config"), r"\(unsafe path\)"),
            (finding(path="src/./app.py"), r"\(unsafe path\)"),
            (finding(line=0), r"\(non-positive line\)"),
            (finding(end_line=0), r"\(non-positive line\)"),
            (finding(line=True), r"\(non-positive line\)"),
            (finding(line=12, end_line=10), r"\(end_line < line\)"),
            (finding(confidence="certain"), r"\(invalid confidence\)"),
            (finding(confidence=""), r"\(invalid confidence\)"),
            (finding(confidence=None), r"\(invalid confidence\)"),
        )
        for item, suffix in cases:
            with self.subTest(item=item, suffix=suffix):
                with self.assertRaisesRegex(e.ReviewAbort, r"^Invalid finding location or confidence " + suffix + r"$") as caught:
                    e.validate_schema({"findings": [item]})
                message = str(caught.exception)
                self.assertNotIn("secret", message)
                self.assertNotIn("PRIVATE_TITLE", message)
        # Artifact tamper check rejects un-normalized ./ paths in recorded outputs.
        tampered = self.tampered(lambda d: d["invocations"]["bundle"][0]["output"].update(
            findings=[finding(path="./src/app.py")]))
        tampered["findings"] = [finding(path="./src/app.py")]
        with self.assertRaisesRegex(e.ReviewAbort, r"\(unsafe path\)"):
            e.validate_result(tampered, POLICY, BUNDLE)

    def test_validate_section_output_normalizes_question_dot_slash_and_rejects_unsafe_paths(self):
        raw = {"findings": [finding(path="./src/app.py")],
               "questions": [{"path": " ./src/helper.py ", "question": "Does caller handle empty state?"}]}
        parsed = e.validate_section_output(raw)
        self.assertEqual("src/app.py", parsed["findings"][0]["path"])
        self.assertEqual("src/helper.py", parsed["questions"][0]["path"])
        self.assertEqual(" ./src/helper.py ", raw["questions"][0]["path"])
        with self.assertRaisesRegex(e.ReviewAbort, "Invalid section question"):
            e.validate_section_output(
                {"findings": [], "questions": [{"path": "./src/helper.py", "question": "Still relative?"}]},
                normalize=False)
        for bad in ("./../escape.py", "/etc/passwd", "./.git/HEAD", "src/./helper.py", "", "  ", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(e.ReviewAbort, r"Invalid section question \(unsafe path\)$"):
                e.validate_section_output({"findings": [], "questions": [{"path": bad, "question": "Check?"}]})

    def test_receipt_check_rejects_unsafe_opened_path(self):
        data = self.tampered(lambda d: d["invocations"]["bundle"][0]["receipt"].update(files_opened=["../key"]))
        with self.assertRaisesRegex(e.ReviewAbort, "receipt is invalid"):
            e.validate_result(data, POLICY, BUNDLE)

    def test_missing_invalid_limit_and_failed_receipts_never_mean_clean(self):
        good = result()
        for bad in (None, {}, {"passes": []}, {"passes": [good["receipt"]["passes"][0]]}):
            with self.subTest(bad=bad), self.assertRaises(e.ReviewAbort):
                e.validate_result({**good, "receipt": bad}, POLICY, BUNDLE)
        for key, value in (("status", "budget_stop"), ("turns", POLICY["max_turns"] + 1), ("turns", True),
                           ("cost_usd", POLICY["max_budget_usd"] + 1), ("cost_usd", None), ("cost_usd", float("nan")),
                           ("usage", {}), ("usage", {"input_tokens": True, "output_tokens": 2}),
                           ("provider", "other"), ("model", "wrong"), ("strategy", "callers")):
            data = result()
            data["receipt"]["passes"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(e.ReviewAbort):
                e.validate_result(data, POLICY, BUNDLE)

    def test_json_envelope_and_offline_replay_regressions(self):
        fixtures = Path(__file__).parent / "fixtures/agentic"
        for bad in ((fixtures / "fenced-truncated.txt").read_text(), '{} {}', '{"findings":[],"findings":[]}',
                    '{"findings":', '{"cost":NaN}', '```json\n{"findings":[]}\n```'):
            with self.subTest(raw=bad), self.assertRaises(e.ReviewAbort):
                e.strict_json(bad)
        with self.assertRaisesRegex(e.ReviewAbort, "Missing expected"):
            e.validate_result(dict(e.strict_json((fixtures / "empty-receipt.json").read_text()), invocations={}),
                              POLICY, BUNDLE)

    def test_merge_by_location_and_mechanism_preserves_distinct_defects(self):
        merged = e.merge_findings([[finding(confidence="low")],
                                   [finding(mechanism="  RESOLVED state  is not copied "),
                                    finding(mechanism="Cancellation interrupts the transfer")]])
        self.assertEqual(2, len(merged))
        self.assertTrue(all(f["confidence"] == "high" for f in merged))
        e.validate_result(e.combine_results(POLICY, [("bundle", [record("bundle", [finding(confidence="low")])]),
                                                     ("callers", [record("callers", [
                                                         finding(mechanism="  RESOLVED state  is not copied "),
                                                         finding(mechanism="Cancellation interrupts the transfer")])])]),
                          POLICY, BUNDLE)

    def test_aggregate_findings_follow_the_validated_invocations_not_a_fixed_twelve(self):
        many = [finding(path=f"src/f{i}.py") for i in range(e.MAX_FINDINGS)]
        outputs = [[finding(path=f"src/f{section}_{i}.py") for i in range(e.MAX_FINDINGS)] for section in range(5)]
        merged = e.merge_findings(outputs)
        self.assertEqual(5 * e.MAX_FINDINGS, len(merged))
        self.assertGreater(len(merged), len(POLICY["passes"]) * e.MAX_FINDINGS)
        self.assertEqual(e.MAX_FINDINGS, len(e.merge_findings([many])))
        with self.assertRaises(e.ReviewAbort):
            e.merge_findings([many + [finding(path="src/extra.py")]])

    def test_forged_merged_findings_and_foreign_invocations_never_validate(self):
        data = result([finding()])
        data["findings"] = [finding(title="Injected defect")]
        with self.assertRaisesRegex(e.ReviewAbort, "Merged findings differ"):
            e.validate_result(data, POLICY, BUNDLE)
        for mutate in (lambda d: d["invocations"]["bundle"][0].update(manifest_root="2" * 64),
                       lambda d: d["invocations"]["bundle"][0].update(section_sha256="3" * 64),
                       lambda d: d["invocations"]["bundle"][0].update(section=1),
                       lambda d: d["invocations"]["bundle"][0].update(kind="consolidation"),
                       lambda d: d["invocations"]["bundle"].append(record()),
                       lambda d: d["invocations"].update(bundle=[]),
                       lambda d: d["invocations"].update(other=[record()])):
            data = self.tampered(mutate)
            with self.subTest(mutate=mutate), self.assertRaises(e.ReviewAbort):
                e.validate_result(data, POLICY, BUNDLE)


class ClaudeTests(unittest.TestCase):
    def test_native_read_receipt_and_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            parsed = e.claude_result(transcript(), POLICY, BUNDLE, "bundle", Path(tmp))
        self.assertEqual([], parsed["findings"])
        self.assertEqual(["src/app.py"], parsed["receipt"]["files_opened"])

    def test_reading_unsafe_paths_inside_head_does_not_discard_the_pass(self):
        events = transcript()
        events[1:1] = [
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "git-1", "name": "Read", "input": {"file_path": ".git/HEAD"}}]}},
            {"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "git-1", "is_error": False, "content": "ref"}]}}]
        with tempfile.TemporaryDirectory() as tmp:
            parsed = e.claude_result(events, POLICY, BUNDLE, "bundle", Path(tmp))
        self.assertEqual(["src/app.py"], parsed["receipt"]["files_opened"])
        events = [e for e in events if e.get("type") != "user" or e["message"]["content"][0]["tool_use_id"] != "read-1"]
        with tempfile.TemporaryDirectory() as tmp:
            parsed = e.claude_result(events, POLICY, BUNDLE, "bundle", Path(tmp))
        # A failed or missing read is not counted, and the summary reports the file.
        self.assertEqual([], parsed["receipt"]["files_opened"])
        regions = dict(BUNDLE, files=[dict(BUNDLE["files"][0], content="regions")])
        self.assertEqual(["src/app.py"], e.unopened_regions(regions, [parsed["receipt"]]))

    def test_text_message_events_are_tolerated_without_crediting_reads(self):
        events = transcript()
        # Claude Code stream-json can emit an event whose message is plain text.
        events[1:1] = [{"type": "system", "message": "context compacted"}]
        with tempfile.TemporaryDirectory() as tmp:
            parsed = e.claude_result(events, POLICY, BUNDLE, "bundle", Path(tmp))
        self.assertEqual(["src/app.py"], parsed["receipt"]["files_opened"])

    def test_provider_stops_invalid_schema_model_drift_and_tools_fail_closed(self):
        for subtype in ("error_max_turns", "error_max_budget_usd", "error_during_execution", "error_max_structured_output_retries"):
            events = transcript()
            events[-1]["subtype"] = subtype
            with self.subTest(subtype=subtype), self.assertRaises(e.ReviewAbort):
                e.claude_result(events, POLICY, BUNDLE, "bundle", Path("/head"))
        variants = []
        events = transcript(); events[-1].pop("structured_output"); variants.append(events)
        events = transcript(); events[-1]["modelUsage"] = {"other-model": {}}; variants.append(events)
        events = transcript(); events[0]["message"]["content"][0]["name"] = "Bash"; variants.append(events)
        events = transcript(); events[0]["message"]["content"][0]["name"] = "mcp__github__write"; variants.append(events)
        failed_read = transcript(); failed_read[1]["message"]["content"][0]["is_error"] = True
        with tempfile.TemporaryDirectory() as tmp:
            parsed = e.claude_result(failed_read, POLICY, BUNDLE, "bundle", Path(tmp))
        self.assertEqual([], parsed["receipt"]["files_opened"])
        variants.extend([transcript()[:-1], transcript() + [transcript()[-1]], transcript() + [{"type": "extra"}]])
        for events in variants:
            with self.subTest(events=events), self.assertRaises(e.ReviewAbort):
                e.claude_result(events, POLICY, BUNDLE, "bundle", Path("/head"))

    def test_uncapped_policy_omits_claude_budget_flag_and_still_requires_cost_receipt(self):
        uncapped = dict(POLICY, max_budget_usd=None)
        omitted = {k: v for k, v in POLICY.items() if k != "max_budget_usd"}
        for settings in (uncapped, omitted):
            with self.subTest(has_key="max_budget_usd" in settings):
                args = e.claude_args(settings)
                self.assertNotIn("--max-budget-usd", args)
                self.assertEqual(str(POLICY["max_turns"]), args[args.index("--max-turns") + 1])
                high_cost = dict(receipt("bundle"), cost_usd=25.0)
                self.assertEqual(high_cost, e.validate_receipt(high_cost, settings, BUNDLE, "bundle"))
                for bad in (None, -1, True, float("nan"), float("inf")):
                    with self.assertRaisesRegex(e.ReviewAbort, "valid cost receipt"):
                        e.validate_receipt(dict(receipt("bundle"), cost_usd=bad), settings, BUNDLE, "bundle")

    def test_dry_cli_forwards_restrictions_budget_schema_and_no_github_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args_file = root / "args.json"
            cli = root / "claude"
            cli.write_text("#!/usr/bin/env python3\nimport json,os,sys\n"
                           f"open({str(args_file)!r},'w').write(json.dumps({{'args':sys.argv[1:],'cwd':os.getcwd(),'env':list(os.environ)}}))\n"
                           "sys.stdin.read()\n" +
                           "\n".join("print(" + json.dumps(event).__repr__() + ")" for event in transcript()))
            cli.chmod(0o700)
            with patch.dict(os.environ, {"PATH": str(root) + os.pathsep + os.environ["PATH"],
                                         "GITHUB_TOKEN": "fixture-not-forwarded", "ORG_MEMBERS_TOKEN": "fixture-not-forwarded"}):
                actual = e.run_claude(POLICY, BUNDLE, "bundle", root)
            observed = json.loads(args_file.read_text())
            args = observed["args"]
            self.assertEqual("Read,Grep,Glob", args[args.index("--tools") + 1])
            self.assertEqual('{"mcpServers":{}}', args[args.index("--mcp-config") + 1])
            for required in ("--restricted", "--strict-mcp-config", "--disable-slash-commands", "--json-schema"):
                self.assertIn(required, args)
            self.assertIn("mcp__*", args[args.index("--disallowedTools") + 1])
            self.assertEqual(str(POLICY["max_turns"]), args[args.index("--max-turns") + 1])
            self.assertEqual(str(POLICY["max_budget_usd"]), args[args.index("--max-budget-usd") + 1])
            self.assertNotIn("GITHUB_TOKEN", observed["env"])
            self.assertNotIn("ORG_MEMBERS_TOKEN", observed["env"])
            self.assertEqual(str(root), observed["cwd"])
            self.assertEqual([], actual["findings"])

    def test_nonzero_exit_and_timeout_are_fixed_errors_without_retry(self):
        from types import SimpleNamespace as NS
        for value in (NS(returncode=1, stdout="", stderr="private provider body"),
                      subprocess.TimeoutExpired(["claude"], 1)):
            with patch.object(e.subprocess, "run", side_effect=value if isinstance(value, Exception) else None,
                              return_value=value) as run, self.assertRaises(e.ReviewAbort) as stopped:
                e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
            self.assertEqual(1, run.call_count)
            expected = "provider_timeout" if isinstance(value, subprocess.TimeoutExpired) else None
            self.assertEqual(expected, e.reliability.reason(stopped.exception))

    # Shapes recorded from the pinned CLI 2.1.312 against a fixture API (no model call).
    def api_failure(self, error, status, extra=None):
        assistant = {"type": "assistant", "error": error,
                     "message": {"content": [{"type": "text", "text": "API Error: SECRET provider body"}]}}
        result = {"type": "result", "subtype": "success", "is_error": True, "api_error_status": status,
                  "terminal_reason": "api_error", "num_turns": 1, "result": "SECRET provider body",
                  "errors": ["SECRET provider body"]}
        result.update(extra or {})
        return [assistant, result]

    def billing_refusal(self):
        # Native Claude Code 2.1.312 against an HTTP 400 fixture API, not
        # provider-message matching. The synthetic assistant is not model output.
        events = self.api_failure("billing_error", 400)
        usage = {name: 0 for name in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                                      "cache_read_input_tokens")}
        events[0].update(is_api_error_message=True, api_error_status=400)
        events[0]["message"]["usage"] = dict(usage)
        events[1].update(usage=dict(usage), total_cost_usd=0, modelUsage={})
        return events

    def test_initial_billing_fallback_is_once_and_shared_across_passes(self):
        from types import SimpleNamespace as NS
        refusal = NS(returncode=1, stdout="\n".join(map(json.dumps, self.billing_refusal())))
        success = NS(returncode=0, stdout="\n".join(map(json.dumps, transcript())))
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-primary",
                                    "ANTHROPIC_API_KEY_2": "fixture-secondary"}), \
                patch.object(e.subprocess, "run", side_effect=[refusal, success, success]) as run:
            credentials = e.ClaudeCredentials()
            for strategy in ("bundle", "callers"):
                e.run_claude(POLICY, BUNDLE, strategy, Path("/head"), credentials=credentials)
        environments = [call.kwargs["env"] for call in run.call_args_list]
        self.assertEqual(["fixture-primary", "fixture-secondary", "fixture-secondary"],
                         [env["ANTHROPIC_API_KEY"] for env in environments])
        self.assertTrue(all("ANTHROPIC_API_KEY_2" not in env for env in environments))
        self.assertEqual(run.call_args_list[0].kwargs["input"], run.call_args_list[1].kwargs["input"])

    def test_fallback_needs_complete_zero_work_billing_evidence(self):
        from types import SimpleNamespace as NS
        positive_usage = self.billing_refusal(); positive_usage[1]["usage"]["input_tokens"] = 1
        partial = self.billing_refusal(); partial.insert(0, transcript()[0])
        missing_usage = self.billing_refusal(); del missing_usage[1]["usage"]
        rate = self.billing_refusal(); rate[0]["error"] = "rate_limit"; rate[1]["api_error_status"] = 429
        cases = [positive_usage, partial, missing_usage, rate, self.billing_refusal()[:-1]]
        for events in cases:
            stdout = "\n".join(map(json.dumps, events))
            with self.subTest(events=events), patch.dict(os.environ, {
                    "ANTHROPIC_API_KEY": "fixture-primary", "ANTHROPIC_API_KEY_2": "fixture-secondary"}), \
                    patch.object(e.subprocess, "run", return_value=NS(returncode=1, stdout=stdout)) as run, \
                    self.assertRaises(e.ReviewAbort):
                e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
            self.assertEqual(1, run.call_count)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-primary",
                                    "ANTHROPIC_API_KEY_2": "fixture-secondary"}):
            credentials = e.ClaudeCredentials()
            self.assertFalse(credentials.fallback("not JSON\n" + "\n".join(map(json.dumps, self.billing_refusal()))))

    def test_fallback_keeps_the_original_timeout_and_supports_secondary_only(self):
        from types import SimpleNamespace as NS
        refusal = NS(returncode=1, stdout="\n".join(map(json.dumps, self.billing_refusal())))
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-primary",
                                    "ANTHROPIC_API_KEY_2": "fixture-secondary"}), \
                patch.object(e.time, "monotonic", side_effect=[0, 0, POLICY["ai_timeout"] + 1]), \
                patch.object(e.subprocess, "run", return_value=refusal) as run:
            with self.assertRaisesRegex(e.ReviewAbort, "Provider timed out"):
                e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
            self.assertEqual(1, run.call_count)
        success = NS(returncode=0, stdout="\n".join(map(json.dumps, transcript())))
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "", "ANTHROPIC_API_KEY_2": "fixture-secondary"}), \
                patch.object(e.subprocess, "run", return_value=success) as run:
            e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
            self.assertEqual(1, run.call_count)
            self.assertEqual("fixture-secondary", run.call_args.kwargs["env"]["ANTHROPIC_API_KEY"])

    def test_each_zero_work_billing_field_is_required_for_fallback(self):
        self.assertTrue(e.initial_billing_refusal(self.billing_refusal()))
        text_block = {"type": "text", "text": "x"}
        mutations = {
            "assistant error": lambda v: v[0].update(error="server_error"),
            "assistant api flag": lambda v: v[0].update(is_api_error_message=False),
            "assistant status": lambda v: v[0].update(api_error_status=401),
            "assistant status bool": lambda v: v[0].update(api_error_status=True),
            "assistant content empty": lambda v: v[0]["message"].update(content=[]),
            "assistant content tool use": lambda v: v[0]["message"].update(
                content=[{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]),
            "assistant mixed content": lambda v: v[0]["message"].update(
                content=[text_block, {"type": "tool_use", "id": "t", "name": "Read", "input": {}}]),
            "assistant output tokens": lambda v: v[0]["message"]["usage"].update(output_tokens=1),
            "result is_error": lambda v: v[1].update(is_error=False),
            "result terminal reason": lambda v: v[1].update(terminal_reason="completed"),
            "result status": lambda v: v[1].update(api_error_status=500),
            "result turns": lambda v: v[1].update(num_turns=2),
            "result model usage": lambda v: v[1].update(modelUsage={"claude-sonnet-5-5": {}}),
            "result cost": lambda v: v[1].update(total_cost_usd=0.01),
            "result cost not finite": lambda v: v[1].update(total_cost_usd=float("nan")),
            "result cache read": lambda v: v[1]["usage"].update(cache_read_input_tokens=1),
            "result cache write": lambda v: v[1]["usage"].update(cache_creation_input_tokens=1),
            "result usage bool": lambda v: v[1]["usage"].update(input_tokens=False),
            "stray user event": lambda v: v.insert(1, {"type": "user", "message": {}}),
            "stray system event": lambda v: v.insert(0, {"type": "system", "subtype": "api_retry"}),
            "second result": lambda v: v.append(dict(v[1])),
        }
        for name, mutate in mutations.items():
            events = self.billing_refusal()
            mutate(events)
            with self.subTest(name):
                self.assertFalse(e.initial_billing_refusal(events))
        accepted = self.billing_refusal()
        accepted.insert(0, {"type": "system", "subtype": "init"})
        self.assertTrue(e.initial_billing_refusal(accepted))

    def test_fallback_attempt_gets_only_the_remaining_pass_deadline(self):
        from types import SimpleNamespace as NS
        refusal = NS(returncode=1, stdout="\n".join(map(json.dumps, self.billing_refusal())))
        success = NS(returncode=0, stdout="\n".join(map(json.dumps, transcript())))
        deadline = POLICY["ai_timeout"]
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-primary",
                                    "ANTHROPIC_API_KEY_2": "fixture-secondary"}), \
                patch.object(e.time, "monotonic", side_effect=[0, 0, deadline - 100]), \
                patch.object(e.subprocess, "run", side_effect=[refusal, success]) as run:
            e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
        self.assertEqual([deadline, 100], [call.kwargs["timeout"] for call in run.call_args_list])

    def test_credential_hints_name_both_anthropic_secrets(self):
        # The failing key can be the fallback one, so a hint naming only the primary is inert.
        self.assertIn("ANTHROPIC_API_KEY ", e.CLAUDE_ERROR_CAUSES["authentication_failed"])
        self.assertIn("ANTHROPIC_API_KEY_2", e.CLAUDE_ERROR_CAUSES["authentication_failed"])
        self.assertIn("each configured Anthropic key", e.CLAUDE_ERROR_CAUSES["billing_error"])

    def test_both_billing_refusals_stop_and_later_pass_cannot_switch(self):
        from types import SimpleNamespace as NS
        refusal = NS(returncode=1, stdout="\n".join(map(json.dumps, self.billing_refusal())))
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-primary",
                                    "ANTHROPIC_API_KEY_2": "fixture-secondary"}), \
                patch.object(e.subprocess, "run", return_value=refusal) as run:
            with self.assertRaisesRegex(e.ReviewAbort, "Anthropic billing error"):
                e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
            self.assertEqual(2, run.call_count)
            run.reset_mock()
            credentials = e.ClaudeCredentials(); credentials.started = True
            with self.assertRaises(e.ReviewAbort):
                e.run_claude(POLICY, BUNDLE, "callers", Path("/head"), credentials=credentials)
            self.assertEqual(1, run.call_count)
        for primary, secondary in (("fixture-primary", ""), ("fixture-primary", "fixture-primary")):
            with patch.dict(os.environ, {"ANTHROPIC_API_KEY": primary, "ANTHROPIC_API_KEY_2": secondary}), \
                    patch.object(e.subprocess, "run", return_value=refusal) as run, self.assertRaises(e.ReviewAbort):
                e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
            self.assertEqual(1, run.call_count)

    def test_nonzero_exit_names_the_recorded_claude_cause_without_provider_text(self):
        from types import SimpleNamespace as NS
        cases = {("rate_limit", 429): "Anthropic rate limit", ("server_error", 529): "Anthropic server error",
                 ("authentication_failed", 401): "Anthropic rejected the API key",
                 ("billing_error", 400): "Anthropic billing error"}
        for (error, status), text in cases.items():
            stdout = "\n".join(json.dumps(v) for v in self.api_failure(error, status)) + "\nnot json\n"
            with self.subTest(error=error), patch.object(
                    e.subprocess, "run", return_value=NS(returncode=1, stdout=stdout, stderr="SECRET")) as run:
                with self.assertRaises(e.ReviewAbort) as raised:
                    e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
                message = str(raised.exception)
                self.assertEqual(1, run.call_count)
                self.assertIn(text, message)
                self.assertIn(f"error={error}, HTTP {status}", message)
                self.assertIn("no paid retry", message)
                self.assertNotIn("SECRET", message)

    def test_failed_result_cause_precedence_and_bounds(self):
        # The assistant classification wins over terminal_reason, which wins over subtype.
        self.assertIn("error=rate_limit", e.claude_failure_cause(self.api_failure("rate_limit", 429)))
        # A recoverable assistant error does not hide the reason the pass actually ended.
        events = self.api_failure("max_output_tokens", None, {"terminal_reason": "max_turns", "subtype": "error_max_turns"})
        self.assertIn("Claude reached max_turns (claude terminal_reason=max_turns)", e.claude_failure_cause(events))
        events = self.api_failure("not-a-category", 429)
        self.assertIn("terminal_reason=api_error, HTTP 429", e.claude_failure_cause(events))
        events = [{"type": "result", "subtype": "error_max_turns", "is_error": True, "terminal_reason": "max_turns"}]
        self.assertIn("Claude reached max_turns (claude terminal_reason=max_turns)", e.claude_failure_cause(events))
        events = [{"type": "result", "subtype": "error_max_budget_usd", "is_error": True}]
        self.assertIn("subtype=error_max_budget_usd", e.claude_failure_cause(events))
        events = [{"type": "result", "subtype": "success", "is_error": True, "api_error_status": 503}]
        self.assertIn("(claude api_error_status, HTTP 503)", e.claude_failure_cause(events))
        # Out-of-range or non-integer statuses and unknown values classify nothing.
        for status in (99, 600, "429", True, 429.0):
            events = [{"type": "result", "subtype": "success", "is_error": True, "api_error_status": status}]
            self.assertIsNone(e.claude_failure_cause(events), status)
        for events in ([], None, "text", [1, "x", None], [{"type": "assistant", "error": "made_up"}],
                       [{"type": "result", "terminal_reason": "made_up", "subtype": "made_up"}]):
            self.assertIsNone(e.claude_failure_cause(events), events)
        # Container-shaped categories classify nothing instead of raising (review round 1).
        for bad in ([], {}, ["rate_limit"], {"rate_limit": 1}):
            for events in ([{"type": "assistant", "error": bad}], [{"type": "result", "terminal_reason": bad}],
                           [{"type": "result", "subtype": bad}]):
                self.assertIsNone(e.claude_failure_cause(events), events)
        from types import SimpleNamespace as NS
        stdout = json.dumps({"type": "assistant", "error": []}) + "\n" + json.dumps({"type": "result", "subtype": {}})
        with patch.object(e.subprocess, "run", return_value=NS(returncode=1, stdout=stdout, stderr="")):
            with self.assertRaisesRegex(e.ReviewAbort, "^Claude API/turn/budget/output failure"):
                e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
        self.assertEqual([{"a": 1}], e.lenient_events('{"a": 1}\n{broken\n\n'))
        self.assertEqual([], e.lenient_events(None))

    def test_unclassified_failures_keep_the_fixed_messages(self):
        from types import SimpleNamespace as NS
        with patch.object(e.subprocess, "run", return_value=NS(returncode=1, stdout="garbage", stderr="")):
            with self.assertRaisesRegex(e.ReviewAbort, "^Claude API/turn/budget/output failure"):
                e.run_claude(POLICY, BUNDLE, "bundle", Path("/head"))
        events = transcript(); events[-1]["subtype"] = "made_up"
        with self.assertRaisesRegex(e.ReviewAbort, "^Claude stopped on a turn/budget/API/output limit"):
            e.claude_result(events, POLICY, BUNDLE, "bundle", Path("/head"))

    def test_failed_result_in_a_clean_exit_names_its_cause(self):
        events = transcript()
        events[-1].update(subtype="error_max_budget_usd", is_error=True, terminal_reason="budget_exhausted")
        with self.assertRaisesRegex(e.ReviewAbort, r"max_budget_usd \(claude terminal_reason=budget_exhausted\)"):
            e.claude_result(events, POLICY, BUNDLE, "bundle", Path("/head"))


class CoverageTests(unittest.TestCase):
    def test_unopened_region_files_are_reported_not_refused(self):
        bundle = {"files": [{"path": "src/full.py", "deleted": False, "content": "full"},
                            {"path": "src/big.py", "deleted": False, "content": "regions"},
                            {"path": "src/gone.py", "deleted": True, "content": "none"}]}
        r = receipt("bundle")
        r["files_opened"] = []
        # Every changed line is in the bundle, so the pass stands.
        self.assertEqual(r, e.validate_receipt(r, POLICY, bundle, "bundle"))
        # Only region-only, undeleted files that no pass opened are reported.
        self.assertEqual(["src/big.py"], e.unopened_regions(bundle, [r]))
        other = dict(r, files_opened=["src/big.py"])
        self.assertEqual([], e.unopened_regions(bundle, [r, other]))
        self.assertEqual([], e.unopened_regions({"files": [bundle["files"][0]]}, [r]))


class CodexTests(unittest.TestCase):
    def test_exit_after_pipe_closure_uses_the_existing_deadline(self):
        proc = Mock(spec=subprocess.Popen)
        proc.wait.side_effect = subprocess.TimeoutExpired(["private"], 1)
        with patch.object(e.time, "monotonic", return_value=9), self.assertRaises(e.ProviderTimeoutAbort) as stopped:
            e.wait_for_codex(proc, 10)
        proc.wait.assert_called_once_with(timeout=1)
        self.assertNotIn("private", str(stopped.exception))

    def test_native_rollout_usage_read_success_and_per_pass_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            sessions = home / "sessions"; sessions.mkdir()
            events = [
              {"type": "turn_context", "payload": {"model": "gpt-6-luna"}},
              {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command", "call_id": "r",
               "arguments": json.dumps({"cmd": "cat -- src/app.py", "workdir": "/head"})}},
              {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "r",
               "output": "Process exited with code 0\nOutput:\nsource"}},
              {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
                  "input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}}}]
            (sessions / "rollout.jsonl").write_text("\n".join(json.dumps(v) for v in events))
            turns, usage, opened, cost = e.codex_progress(home, Path("/head"), model="gpt-6-luna")
            self.assertEqual(1, turns)
            self.assertEqual(["src/app.py"], opened)
            self.assertAlmostEqual((100 * 0.10 + 20 * 0.50) / 1_000_000, cost)
            # Prices from https://developers.openai.com/api/docs/pricing , per 1M tokens.
            for model, rate_in, rate_out in (("gpt-6.1-sol", 2.00, 10.00), ("gpt-6.2-sol", 2.00, 10.00),
                                             ("gpt-6-astra", 10.00, 50.00), ("gpt-6.3-astra", 8.00, 40.00),
                                             ("gpt-6.1-terra", 1.00, 5.00)):
                self.assertAlmostEqual((100 * rate_in + 20 * rate_out) / 1_000_000,
                                       e.codex_progress(home, Path("/head"), model=model)[3])
            # A model without a sourced price never yields a cost, so the receipt is refused.
            self.assertIsNone(e.codex_progress(home, Path("/head"), model="unpriced")[3])
            self.assertEqual(opened, e.codex_progress(home, Path("/head"), strict=True, model="gpt-6-luna")[2])
            with self.assertRaisesRegex(e.ReviewAbort, "configured model"):
                e.codex_progress(home, Path("/head"), strict=True, model="other")
            # Repeated token totals do not count as new inference.
            with (sessions / "rollout.jsonl").open("a") as f: f.write("\n"+json.dumps(events[-1]))
            self.assertEqual(1, e.codex_progress(home, Path("/head"))[0])

    def test_zsh_wrapper_never_supplies_a_read(self):
        for shell in ("zsh", "/bin/zsh"):
            self.assertIsNone(e.codex_plain_read([shell, "-lc", "cat -- src/app.py"]))
        for shell in ("bash", "/bin/bash", "/usr/bin/bash", "sh", "/bin/sh", "/usr/bin/sh"):
            with self.subTest(shell=shell):
                self.assertEqual("src/app.py", e.codex_plain_read([shell, "-c", "cat -- src/app.py"]))

    def test_codex_error_cause_uses_codex_classification_never_provider_text(self):
        secret = "provider body req_fixture-only"
        self.assertEqual("OpenAI rate limit; request the review again after it resets "
                         "(codex_error_info=rate_limit_exceeded); no paid retry",
                         e.codex_error_cause({"message": secret, "codex_error_info": "rate_limit_exceeded"}))
        disconnected = e.codex_error_cause({"message": secret, "codex_error_info": {
            "response_stream_disconnected": {"http_status_code": 502}}})
        self.assertIn("codex_error_info=response_stream_disconnected, HTTP 502", disconnected)
        # HTTP 401 wrapped inside http_connection_failed still identifies an API key rejection.
        unauth = e.codex_error_cause({"codex_error_info": {"http_connection_failed": {"http_status_code": 401}}})
        self.assertEqual("OpenAI rejected the API key; check the OPENAI_API_KEY secret "
                         "(codex_error_info=http_connection_failed, HTTP 401); no paid retry", unauth)
        # claude_abort handles unknown terminal_reason consistently for error_max_budget_usd.
        self.assertIsInstance(
            e.claude_abort([{"type": "result", "subtype": "error_max_budget_usd", "terminal_reason": "future_enum"}], "fb"),
            e.BudgetLimitAbort,
        )
        # Status is a published integer range; anything else is dropped, not echoed.
        for code in (None, 99, 600, "502", True):
            cause = e.codex_error_cause({"codex_error_info": {"http_connection_failed": {"http_status_code": code}}})
            self.assertTrue(cause.startswith("OpenAI connection failed"))
            self.assertNotIn("HTTP", cause)
        self.assertIn("unclassified Codex error", e.codex_error_cause({"codex_error_info": "other"}))
        for value in ({"codex_error_info": "not_a_variant"}, {"codex_error_info": {"a": {}, "b": {}}},
                      {"codex_error_info": ["rate_limit_exceeded"]}, {"message": secret}, None, "other"):
            self.assertIsNone(e.codex_error_cause(value))
        for cause in map(e.codex_error_cause, ({"codex_error_info": k} for k in e.CODEX_ERROR_CAUSES)):
            self.assertNotIn(secret, cause)

    def test_codex_failure_cause_reads_the_last_recorded_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            self.assertIsNone(e.codex_failure_cause(home))
            (home / "sessions/2026/10/30").mkdir(parents=True)
            events = [
                {"type": "event_msg", "payload": {"type": "error", "message": "x", "codex_error_info": "server_overloaded"}},
                {"type": "event_msg", "payload": {"type": "task_complete", "last_agent_message": None,
                 "error": {"message": "stream disconnected before completion", "codex_error_info": "unauthorized"}}},
            ]
            (home / "sessions/2026/10/30/rollout.jsonl").write_text(
                "\n".join(json.dumps(v) for v in events) + "\n{truncated")
            cause = e.codex_failure_cause(home)
            # First classified error, matching codex_progress, which aborts on the first error event.
            self.assertTrue(cause.startswith("OpenAI server overloaded"))
            self.assertNotIn("stream disconnected", cause)
            # A turn that completed without an error object leaves no cause.
            (home / "sessions/2026/10/30/rollout.jsonl").write_text(json.dumps(
                {"type": "event_msg", "payload": {"type": "task_complete", "last_agent_message": "done"}}))
            self.assertIsNone(e.codex_failure_cause(home))

    def test_codex_failure_cause_never_raises_on_bad_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            classified = json.dumps({"type": "event_msg", "payload": {"type": "error", "codex_error_info": "unauthorized"}})
            (home / "sessions/a.jsonl").write_text('null\n[]\n5\n"text"\n' + "[" * 100000 + "\n")
            (home / "sessions/b.jsonl").write_bytes(b"\xff\xfe not utf-8\n")
            self.assertIsNone(e.codex_failure_cause(home))
            (home / "sessions/c.jsonl").write_text(classified)
            self.assertTrue(e.codex_failure_cause(home).startswith("OpenAI rejected the API key"))
            (home / "sessions/d.jsonl").mkdir()  # an unreadable entry matching the glob
            self.assertTrue(e.codex_failure_cause(home).startswith("OpenAI rejected the API key"))
            # A rollout from an earlier pass in a shared home is not this pass's cause.
            self.assertIsNone(e.codex_failure_cause(home, frozenset({home / "sessions/c.jsonl"})))

    def test_codex_progress_names_the_classified_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            rollout = home / "sessions/rollout.jsonl"
            rollout.write_text(json.dumps({"type": "event_msg", "payload": {
                "type": "error", "message": "private", "codex_error_info": "rate_limit_exceeded"}}))
            with self.assertRaisesRegex(e.ReviewAbort, r"OpenAI rate limit.*codex_error_info=rate_limit_exceeded"):
                e.codex_progress(home, Path("/head"))
            rollout.write_text(json.dumps({"type": "event_msg", "payload": {"type": "error", "message": "private"}}))
            with self.assertRaisesRegex(e.ReviewAbort, "^Codex reported an API or runtime error; pass incomplete$"):
                e.codex_progress(home, Path("/head"))

    def test_failed_codex_exit_reports_the_recorded_cause(self):
        settings = dict(POLICY, model="gpt-6.1-terra", provider="codex")
        with tempfile.TemporaryDirectory() as tmp:
            home, workspace = Path(tmp) / "home", Path(tmp) / "work"
            (home / "sessions").mkdir(parents=True); workspace.mkdir()
            python = os.environ.get("PYTHON", "python3")
            failing = [python, "-c", "import sys; sys.exit(1)"]
            # Like Codex, this process writes its own rollout during the pass, then fails.
            recorded = json.dumps({"type": "event_msg", "payload": {"type": "task_complete", "error": {
                "message": "private", "codex_error_info": {"response_stream_disconnected": {"http_status_code": None}}}}})
            def writes_then_fails(settings, head, pass_home, schema, output, action):
                return [python, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); "
                        "sys.exit(1)", str(pass_home / "sessions/rollout.jsonl"), recorded]
            # A rollout left by an earlier pass in the shared home.
            (home / "sessions/earlier.jsonl").write_text(json.dumps({"type": "event_msg", "payload": {
                "type": "task_complete", "error": {"codex_error_info": "unauthorized"}}}))
            with patch.object(e, "configure_codex"):
                with patch.object(e, "codex_command", return_value=failing), \
                        self.assertRaisesRegex(e.ReviewAbort, "^Codex action failed; inspect provider account"):
                    e.run_codex(settings, EMPTY, "callers", Path(tmp), "/action", home, workspace)
                launcher_failure = [python, "-c", "import sys; "
                    "sys.stderr.write('Error: Could not restrict access to /private/provider-text.\\n'); sys.exit(1)"]
                with patch.object(e, "codex_command", return_value=launcher_failure), \
                        self.assertRaisesRegex(e.ReviewAbort, "codex_action_error=privilege_removal") as caught:
                    e.run_codex(settings, EMPTY, "callers", Path(tmp), "/action", home, workspace)
                self.assertNotIn("private", str(caught.exception))
                self.assertNotIn("provider-text", str(caught.exception))
                with patch.object(e, "codex_command", side_effect=writes_then_fails), \
                        self.assertRaisesRegex(e.ReviewAbort,
                                               r"^OpenAI response stream disconnected; request the review again "
                                               r"\(codex_error_info=response_stream_disconnected\); no paid retry$"):
                    e.run_codex(settings, EMPTY, "callers", Path(tmp), "/action", home, workspace)
            self.assertEqual([], list(workspace.iterdir()), "failed pass retained runtime files")

    def test_single_request_above_the_allowance_aborts(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            event = {"type": "event_msg", "payload": {"type": "token_count", "info": {
                "total_token_usage": {"input_tokens": 300_000, "output_tokens": 10, "total_tokens": 300_010},
                "last_token_usage": {"input_tokens": 300_000, "output_tokens": 10, "total_tokens": 300_010}}}}
            (home / "sessions/rollout.jsonl").write_text(json.dumps(event))
            with self.assertRaisesRegex(e.ReviewAbort, "exceeded the review depth's max_model_tokens"):
                e.codex_progress(home, Path("/head"), model="gpt-6.1-terra", request_limit=256_000)
            # At the allowance it is accepted; without a limit (old callers) it is unchanged.
            self.assertEqual(1, e.codex_progress(home, Path("/head"), model="gpt-6.1-terra",
                                                 request_limit=300_000)[0])
            self.assertEqual(1, e.codex_progress(home, Path("/head"), model="gpt-6.1-terra")[0])

    def test_each_completed_response_requires_fresh_usage(self):
        # Native 0.165.0 retains prior counters when response.completed omits usage.
        # session/turn.rs emits token_count after response output and pending tools.
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            rollout = home / "sessions/rollout.jsonl"
            response = {"type": "response_item", "payload": {
                "type": "message", "role": "assistant", "content": []}}
            usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
            count = {"type": "event_msg", "payload": {"type": "token_count", "info": {
                "last_token_usage": usage, "total_token_usage": usage}}}
            for events in ([response, {"type": "event_msg", "payload": {
                                "type": "token_count", "info": None}}],
                           [response, {"type": "event_msg", "payload": {
                                "type": "token_count", "info": {"last_token_usage": None, "total_token_usage": None}}}],
                           [response, {"type": "event_msg", "payload": {
                                "type": "token_count", "info": "malformed"}}],
                           [response, count, response, count]):
                rollout.write_text("\n".join(map(json.dumps, events)))
                with self.assertRaisesRegex(e.UsageIncompleteAbort, "fresh token usage"):
                    e.codex_progress(home, Path("/head"), request_limit=256_000)
            context = {"type": "turn_context", "payload": {"model": "gpt-6.1-terra"}}
            rollout.write_text("\n".join(map(json.dumps, [context, response])))
            with self.assertRaisesRegex(e.UsageIncompleteAbort, "fresh token usage"):
                e.codex_progress(home, Path("/head"), strict=True,
                                 model="gpt-6.1-terra", request_limit=256_000)
            for kind in ("function_call", "custom_tool_call", "reasoning", "local_shell_call",
                         "tool_search_call", "web_search_call", "image_generation_call", "compaction"):
                item = {"type": "response_item", "payload": {"type": kind}}
                rollout.write_text("\n".join(map(json.dumps, [response, count, item, count])))
                with self.assertRaisesRegex(e.UsageIncompleteAbort, "fresh token usage", msg=kind):
                    e.codex_progress(home, Path("/head"), request_limit=256_000)
            # Rate-limit updates and compaction may repeat counters without new output.
            events = [response, count, count, {"type": "compacted", "payload": {}}, count]
            rollout.write_text("\n".join(map(json.dumps, events)))
            self.assertEqual(1, e.codex_progress(home, Path("/head"), request_limit=256_000)[0])
            # A second response with fresh usage, including multiple output items, is valid.
            events = [response, count, response, {"type": "response_item", "payload": {
                "type": "custom_tool_call", "call_id": "next", "name": "exec", "input": ""}},
                {"type": "event_msg", "payload": {"type": "token_count", "info": {
                    "last_token_usage": usage, "total_token_usage": {
                        "input_tokens": 200, "output_tokens": 40, "total_tokens": 240}}}}]
            rollout.write_text("\n".join(map(json.dumps, events)))
            self.assertEqual(2, e.codex_progress(home, Path("/head"), request_limit=256_000)[0])

    def test_cached_input_bills_at_the_cached_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            usage = {"input_tokens": 1000, "cached_input_tokens": 800, "output_tokens": 10, "total_tokens": 1010}
            (home / "sessions/rollout.jsonl").write_text(json.dumps(
                {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": usage}}}))
            # gpt-6.1-terra per 1M: input 1.00, cached input 0.05, output 5.00 (OpenAI pricing page).
            self.assertAlmostEqual((200 * 1.00 + 800 * 0.05 + 10 * 5.00) / 1_000_000,
                                   e.codex_progress(home, Path("/head"), model="gpt-6.1-terra")[3])
            # A cached count above the input total cannot make the input charge negative.
            usage["cached_input_tokens"] = 5000
            (home / "sessions/rollout.jsonl").write_text(json.dumps(
                {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": usage}}}))
            self.assertAlmostEqual((1000 * 0.05 + 10 * 5.00) / 1_000_000,
                                   e.codex_progress(home, Path("/head"), model="gpt-6.1-terra")[3])

    def test_code_mode_command_items_supply_reads_only_when_successful(self):
        def item(path, **over):
            data = {"type": "CommandExecution", "command": ["/bin/bash", "-lc", "sed -n '1,9p' " + path],
                    "cwd": "file:///head", "status": "completed", "exit_code": 0,
                    "parsed_cmd": [{"type": "read", "cmd": "sed -n '1,9p' " + path, "name": path, "path": path}],
                    "aggregated_output": "SOURCE_CONTENT"}
            data.update(over)
            return {"type": "event_msg", "payload": {"type": "item_completed", "item": data}}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            events = [{"type": "response_item", "payload": {"type": "custom_tool_call_output",
                       "output": [{"type": "input_text", "text": "Script completed\nOutput:\n"},
                                  {"type": "input_text", "text": "SOURCE_CONTENT"}]}},
                      item("src/ok.py"), item("src/failed.py", exit_code=1),
                      item("src/declined.py", status="declined"),
                      item("src/elsewhere.py", cwd="file:///other"),
                      item("../outside.py"),
                      item("src/search.py", parsed_cmd=[{"type": "search", "cmd": "rg x", "path": "src/search.py"}]),
                      item("src/nested.py", cwd="file:///head/src", command=["/bin/bash", "-lc", "cat nested.py"], parsed_cmd=[
                          {"type": "read", "cmd": "cat nested.py", "name": "nested.py", "path": "nested.py"}]),
                      {"type": "response_item", "payload": {"type": "item_completed", "item": item("src/x.py")}}]
            (home / "sessions/rollout.jsonl").write_text("\n".join(json.dumps(v) for v in events))
            self.assertEqual(["src/nested.py", "src/ok.py"], e.codex_progress(home, Path("/head"))[2])

    def test_expanded_or_reinterpreted_operands_are_not_literal_reads(self):
        # Bash expands these words before cat runs, so the literal operand is not
        # necessarily the file that was read. Quoted forms are literal and stay admitted.
        for script in ("cat -- pages/[id].tsx", "cat -- a?", "cat -- {x,y}", "cat -- ~",
                       "cat -- #a", "cat -- ;", "cat -- *", "sed -n 1,5p [ab]",
                       "cat -- 'a", "cat -- a'b"):
            with self.subTest(script=script):
                self.assertIsNone(e.codex_plain_read(["/bin/bash", "-lc", script]))
        for script, operand in (("cat -- 'pages/[id].tsx'", "pages/[id].tsx"),
                                ('cat -- "~"', "~"), ("cat -- a\\*", "a*"),
                                ("sed -n '1,9p' 'x{y}'", "x{y}"), ("cat -- a#b", "a#b")):
            with self.subTest(script=script):
                self.assertEqual(operand, e.codex_plain_read(["/bin/bash", "-lc", script]))

    def test_assignment_word_tilde_expansion_cannot_credit_the_literal_file(self):
        # Bash Tilde Expansion also applies after = and : in assignment words
        # passed as command arguments, not just at the beginning of a word.
        with tempfile.TemporaryDirectory() as tmp:
            head = Path(tmp)
            home = head / "home"
            (home / "sessions").mkdir(parents=True)
            for operand in ("x=~/y", "x=a:~/y"):
                expanded = operand.replace("~", "/tmp/target")
                for name, content in ((operand, "UNREAD_LITERAL"), (expanded, "ACTUAL_OTHER_FILE")):
                    path = head / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content)
                script = "cat -- " + operand
                actual = subprocess.run(["/bin/bash", "-c", script], cwd=head,
                                        env={"PATH": os.environ["PATH"], "HOME": "/tmp/target"},
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(0, actual.returncode, actual.stderr)
                self.assertEqual("ACTUAL_OTHER_FILE", actual.stdout)
                item = {"type": "CommandExecution", "command": ["/bin/bash", "-c", script],
                        "cwd": head.as_uri(), "status": "completed", "exit_code": 0,
                        "parsed_cmd": [{"type": "read", "path": operand}]}
                code_mode = [{"type": "event_msg", "payload": {"type": "item_completed", "item": item}}]
                legacy = [
                    {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
                     "call_id": "r", "arguments": json.dumps({"cmd": script, "workdir": str(head)})}},
                    {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "r",
                     "output": "Process exited with code 0\nOutput:\n" + actual.stdout}}]
                for events in (code_mode, legacy):
                    with self.subTest(operand=operand, surface=events[0]["type"]):
                        (home / "sessions/rollout.jsonl").write_text("\n".join(map(json.dumps, events)))
                        self.assertEqual([], e.codex_progress(home, head)[2])
                self.assertIsNone(e.codex_plain_read(["/bin/bash", "-lc", script]))
                self.assertEqual(operand, e.codex_plain_read(["/bin/bash", "-lc", "cat -- '" + operand + "'"]))

    def test_code_mode_skipped_and_hidden_reads_do_not_supply_coverage(self):
        # Codex 0.165.0 native fixture: only ALREADY is printed, but both
        # reads occur in parsed_cmd. The second command never executes.
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            item = {"type": "CommandExecution", "cwd": "file:///head", "status": "completed",
                    "exit_code": 0, "aggregated_output": "SOURCE_CONTENT", "parsed_cmd": [
                        {"type": "read", "cmd": "cat -- already.py", "path": "already.py"},
                        {"type": "read", "cmd": "cat -- unread.py", "path": "unread.py"}]}
            for command in ("cat -- already.py || cat -- unread.py",
                            "cat -- unread.py > /dev/null",
                            "cat -- already.py; cat -- unread.py",
                            "cat -- unread.py | head -n 0",
                            "cat -- already.py\ncat -- unread.py",
                            "cat --help unread.py"):
                with self.subTest(command=command):
                    item["command"] = ["/bin/bash", "-lc", command]
                    event = {"type": "event_msg", "payload": {"type": "item_completed", "item": item}}
                    (home / "sessions/rollout.jsonl").write_text(json.dumps(event))
                    self.assertEqual([], e.codex_progress(home, Path("/head"))[2])
                    # Legacy function calls must not bypass the same guard, even
                    # when operators are adjacent to their operands.
                    legacy = [
                        {"type": "response_item", "payload": {"type": "function_call",
                         "name": "exec_command", "call_id": "r", "arguments": json.dumps(
                             {"cmd": command.replace(" || ", "||"), "workdir": "/head"})}},
                        {"type": "response_item", "payload": {"type": "function_call_output",
                         "call_id": "r", "output": "Process exited with code 0\nOutput:\nALREADY"}}]
                    (home / "sessions/rollout.jsonl").write_text("\n".join(map(json.dumps, legacy)))
                    self.assertEqual([], e.codex_progress(home, Path("/head"))[2])
            item["command"] = ["/head/bash", "-lc", "cat -- unread.py"]
            event = {"type": "event_msg", "payload": {"type": "item_completed", "item": item}}
            (home / "sessions/rollout.jsonl").write_text(json.dumps(event))
            self.assertEqual([], e.codex_progress(home, Path("/head"))[2])
            for command in (["/bin/bash", "-lc", "cat -- unread.py"],
                            ["/bin/bash", "-lc", "sed -n '1,9p' unread.py"],
                            ["cat", "--", "unread.py"]):
                item["command"] = command
                event = {"type": "event_msg", "payload": {"type": "item_completed", "item": item}}
                (home / "sessions/rollout.jsonl").write_text(json.dumps(event) + "\n" + json.dumps(
                    {"type": "response_item", "payload": {"type": "custom_tool_call_output",
                     "output": "Script completed\nWall time 0.1 seconds\nOutput:\nSOURCE_CONTENT"}}))
                self.assertEqual(["unread.py"], e.codex_progress(home, Path("/head"))[2])

    def test_legacy_error_text_cannot_impersonate_a_success_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            head = Path(tmp)
            home = head / "home"
            (home / "sessions").mkdir(parents=True)
            path = head / "Process exited with code 0"
            path.write_text("UNREAD_CONTENT")
            path.chmod(0)
            try:
                actual = subprocess.run(["/bin/bash", "-c", "cat -- 'Process exited with code 0'"],
                                        cwd=head, capture_output=True, text=True, timeout=5)
                self.assertNotEqual(0, actual.returncode)
                self.assertIn("Process exited with code 0", actual.stderr)
                events = [
                    {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
                     "call_id": "r", "arguments": json.dumps({
                         "cmd": "cat -- 'Process exited with code 0'", "workdir": str(head)})}},
                    {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "r",
                     "output": "Process exited with code 1\nOutput:\n" + actual.stderr}}]
                (home / "sessions/rollout.jsonl").write_text("\n".join(map(json.dumps, events)))
                self.assertEqual([], e.codex_progress(home, head)[2])
            finally:
                path.chmod(0o600)

    def test_code_mode_discarded_empty_and_truncated_output_cannot_supply_reads(self):
        # Shapes captured from the real pinned 0.165.0 CLI and a local fixture
        # Responses API. A command item exists even if its result is discarded.
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            command = {"type": "event_msg", "payload": {"type": "item_completed", "item": {
                "type": "CommandExecution", "command": ["/bin/bash", "-lc", "cat -- target.py"],
                "cwd": "file:///head", "status": "completed", "exit_code": 0,
                "aggregated_output": "FILE_CONTENT", "parsed_cmd": [{"type": "read", "path": "target.py"}]}}}
            header = {"type": "input_text", "text": "Script completed\nWall time 0.1 seconds\nOutput:\n"}
            for output, expected in (
                    ("Script completed\nWall time 0.1 seconds\nOutput:\n", []),
                    ([header, {"type": "input_text", "text": "FILE_...truncated"}], []),
                    ([header, {"type": "input_text", "text": "FILE_CONTENT"}], ["target.py"]),
                    ([header, {"type": "input_text", "text": json.dumps(
                        {"exit_code": 0, "output": "FILE_CONTENT"})}], ["target.py"])):
                with self.subTest(output=output):
                    events = [command, {"type": "response_item", "payload": {
                        "type": "custom_tool_call_output", "output": output}}]
                    (home / "sessions/rollout.jsonl").write_text("\n".join(map(json.dumps, events)))
                    opened = e.codex_progress(home, Path("/head"))[2]
                    self.assertEqual(expected, opened)
                    settings = {**POLICY, "provider": "codex", "model": "gpt-6.1-sol"}
                    reported = {**receipt("callers"), "provider": "codex",
                                "model": settings["model"], "files_opened": opened}
                    bundle = {"files": [{"path": "target.py", "deleted": False, "content": "regions"}]}
                    # The pass stands either way; an uncredited read is reported, not counted.
                    e.validate_receipt(reported, settings, bundle, "callers")
                    self.assertEqual([] if expected else ["target.py"],
                                     e.unopened_regions(bundle, [reported]))
            command["payload"]["item"]["aggregated_output"] = ""
            (home / "sessions/rollout.jsonl").write_text(json.dumps(command))
            self.assertEqual([], e.codex_progress(home, Path("/head"))[2])
            # A successful sed beyond EOF returns no file content in legacy mode either.
            events = [
                {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
                 "call_id": "r", "arguments": json.dumps(
                     {"cmd": "sed -n '999999p' target.py", "workdir": "/head"})}},
                {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "r",
                 "output": "Process exited with code 0\nOutput:\n"}}]
            (home / "sessions/rollout.jsonl").write_text("\n".join(map(json.dumps, events)))
            self.assertEqual([], e.codex_progress(home, Path("/head"))[2])

    def test_prompts_name_region_only_files(self):
        bundle = {"files": [{"path": "src/full.py", "deleted": False, "content": "full"},
                            {"path": "src/big.py", "deleted": False, "content": "regions"},
                            {"path": "src/gone.py", "deleted": True, "content": "none"}]}
        text = e.region_guidance(bundle, "with ranged reads")
        self.assertIn("src/big.py", text)
        self.assertNotIn("src/full.py", text)
        self.assertNotIn("src/gone.py", text)
        self.assertNotIn("Open each one", text)
        self.assertEqual("", e.region_guidance({"files": [bundle["files"][0]]}, "with ranged reads"))

    def test_option_words_in_a_cat_read_are_not_receipt_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "sessions").mkdir()
            events = [
              {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command", "call_id": "r",
               "arguments": json.dumps({"cmd": "cat -n src/app.py", "workdir": "/head"})}},
              {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "r",
               "output": "Process exited with code 0\nOutput:\n1 source"}}]
            (home / "sessions/rollout.jsonl").write_text("\n".join(json.dumps(v) for v in events))
            self.assertEqual(["src/app.py"], e.codex_progress(home, Path("/head"))[2])

    def test_jsonl_unicode_in_a_read_is_not_a_truncated_receipt(self):
        events = [
            {"type": "turn_context", "payload": {"model": "gpt-6-luna"}},
            {"type": "response_item", "payload": {"type": "message", "text": "one\u2028two\u0085three"}},
            {"type": "event_msg", "payload": {"type": "token_count", "info": {
                "total_token_usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}}},
        ]
        stream = "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events)
        def parse(text):
            return e.codex_progress(None, Path("/head"), strict=True, model="gpt-6-luna", texts=[("log", text)])
        self.assertEqual(1, parse(stream)[0])
        with self.assertRaises(e.TruncatedReceiptAbort):
            parse(stream + '{"type":')

    def test_truncated_or_missing_native_rollout_is_not_a_complete_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with self.assertRaises(e.ReviewAbort):
                e.codex_progress(home, Path("/head"), strict=True, model="gpt-6-luna")
            (home / "sessions").mkdir()
            (home / "sessions/rollout.jsonl").write_text('{"type":')
            with self.assertRaisesRegex(e.ReviewAbort, "truncated"):
                e.codex_progress(home, Path("/head"), strict=True, model="gpt-6-luna")

    def test_action_home_disables_request_and_stream_retries_without_pr_configuration(self):
        import tomllib
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            config = home / "config.toml"
            config.write_text('model_provider="codex-action-responses-proxy"\n'
                              'default_permissions=":read-only"\n'
                              '[model_providers.codex-action-responses-proxy]\n'
                              'name="Codex Action Responses Proxy"\n'
                              'base_url="http://127.0.0.1:12345/v1"\nwire_api="responses"\n')
            e.configure_codex(home, POLICY)
            data = tomllib.loads(config.read_text())
            self.assertEqual(POLICY["max_model_tokens"], data["model_context_window"])
            provider = data["model_providers"]["codex-action-responses-proxy"]
            self.assertEqual(0, provider["request_max_retries"])
            self.assertEqual(0, provider["stream_max_retries"])
            configured = config.read_text()
            e.configure_codex(home, POLICY)
            self.assertEqual(configured, config.read_text())
            config.write_text(configured.replace("request_max_retries = 0", "request_max_retries = 1"))
            with self.assertRaises(e.ReviewAbort): e.configure_codex(home, POLICY)
            config.write_text('model_provider="untrusted"')
            with self.assertRaisesRegex(e.ReviewAbort, "no inference"):
                e.configure_codex(home, POLICY)

    def test_codex_followup_uses_its_schema_and_only_the_new_rollout(self):
        import sys
        settings = dict(POLICY, model="gpt-6.1-terra", provider="codex")
        value = {"threads": [{"thread": "THREAD", "status": "present", "evidence": []}]}
        with tempfile.TemporaryDirectory() as tmp:
            home, workspace = Path(tmp) / "home", Path(tmp) / "work"
            (home / "sessions").mkdir(parents=True)
            (home / "config.toml").write_text('model_provider="codex-action-responses-proxy"\n'
                '[model_providers.codex-action-responses-proxy]\nbase_url="http://127.0.0.1:12345/v1"\nwire_api="responses"\n')
            events = [
                {"type": "turn_context", "payload": {"model": settings["model"]}},
                {"type": "event_msg", "payload": {"type": "token_count", "info": {
                    "last_token_usage": {"input_tokens": 100, "output_tokens": 20},
                    "total_token_usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}}}]
            def command(settings, head, home, schema, output, action):
                self.assertEqual(jobs.VERIFICATION_SCHEMA, json.loads(schema.read_text()))
                self.assertEqual("Read the head checkout.", output.with_suffix(".prompt").read_text())
                index = len(list((home / "sessions").glob("*.jsonl")))
                return [sys.executable, "-c", "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); "
                    "pathlib.Path(sys.argv[3]).write_text(sys.argv[4]); print('done')",
                    str(output), json.dumps(value), str(home / f"sessions/{index}.jsonl"), "\n".join(map(json.dumps, events))]
            def invoke(current, strategy):
                with patch.object(e, "codex_command", side_effect=command):
                    return e.run_codex(current, EMPTY, strategy, Path(tmp), "/action", home,
                        workspace / strategy, prompt="Read the head checkout.", schema=jobs.VERIFICATION_SCHEMA,
                        validate_output=jobs.validate_verification, output_key="output")

            for strategy, budget in (("first", POLICY["max_budget_usd"]), ("verify-threads", None)):
                result = invoke(dict(settings, max_budget_usd=budget), strategy)
                self.assertEqual(value, result["output"])
                self.assertEqual(1, result["receipt"]["turns"])
                self.assertGreater(result["receipt"]["cost_usd"], 0)
                self.assertEqual(strategy, result["receipt"]["strategy"])

            # The live monitor must deny before receipt validation can reject the same cost.
            with patch.object(e, "validate_receipt") as validate, self.assertRaisesRegex(
                    e.BudgetLimitAbort, "Codex reached the review_depth max_budget_usd"):
                invoke(dict(settings, max_budget_usd=0.0000001), "verify-threads")
            validate.assert_not_called()

    def test_codex_runner_never_inherits_the_anthropic_credential(self):
        seen = {}
        def capture(command, **kwargs):
            seen.update(kwargs["env"])
            raise RuntimeError("stop before inference")
        with tempfile.TemporaryDirectory() as tmp,                 patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-not-forwarded"}),                 patch.object(e, "configure_codex"), patch.object(e.subprocess, "Popen", side_effect=capture),                 self.assertRaises(RuntimeError):
            home = Path(tmp) / "home"; home.mkdir()
            e.run_codex(dict(POLICY, model="gpt-6-luna", provider="codex"), EMPTY, "callers",
                        Path(tmp), Path(tmp), home, Path(tmp) / "work")
        self.assertIn("CODEX_HOME", seen)
        self.assertNotIn("ANTHROPIC_API_KEY", seen)

    def test_action_runner_enforces_read_only_and_schema(self):
        command = e.codex_command(dict(POLICY, model="gpt-6-luna"), Path("/head"), Path("/trusted-home"),
                                  Path("/schema.json"), Path("/output.json"), Path("/pinned-action"))
        self.assertEqual(":read-only", command[command.index("--permission-profile")+1])
        self.assertEqual("/schema.json", command[command.index("--output-schema-file")+1])
        self.assertEqual("drop-sudo", command[command.index("--safety-strategy")+1])
        # The workspace root holds the trusted base checkout; reads must resolve in the PR head.
        self.assertEqual("/head", command[command.index("--cd")+1])
        self.assertNotIn("--full-auto", command)
        with self.assertRaisesRegex(e.ReviewAbort, "no sourced price"):
            e.codex_command(dict(POLICY, model="unknown"), Path("/head"), Path("/home"),
                            Path("/schema"), Path("/out"), Path("/action"))
        for model in ("gpt-6.1-sol", "gpt-6.2-sol", "gpt-6-astra", "gpt-6.3-astra"):
            command = e.codex_command(dict(POLICY, model=model), Path("/head"), Path("/home"),
                                      Path("/schema"), Path("/out"), Path("/action"))
            self.assertEqual(model, command[command.index("--model")+1])
        # Above 272K input tokens OpenAI bills long-context rates the estimator does not model.
        self.assertIsNotNone(e.codex_command(dict(POLICY, model="gpt-6.1-sol", max_model_tokens=272_000),
                                             Path("/head"), Path("/home"), Path("/schema"), Path("/out"), Path("/action")))
        with self.assertRaisesRegex(e.ReviewAbort, "short-context"):
            e.codex_command(dict(POLICY, model="gpt-6.1-sol", max_model_tokens=272_001), Path("/head"),
                            Path("/home"), Path("/schema"), Path("/out"), Path("/action"))


class AllowanceGuardTests(unittest.TestCase):
    """Each size guard refuses input over the depth's own allowance (here 24,000 after output)."""
    DEPTH = dict(POLICY, max_model_tokens=40_000, max_output_tokens=16_000)
    LIMIT = 24_000

    def test_claude_request_over_the_depth_allowance_aborts(self):
        for total, refused in ((self.LIMIT, False), (self.LIMIT + 1, True)):
            events = transcript()
            events[0]["message"]["usage"] = {"input_tokens": 10, "cache_read_input_tokens": total - 10,
                                             "output_tokens": 5}
            with self.subTest(total=total), tempfile.TemporaryDirectory() as tmp:
                if refused:
                    with self.assertRaisesRegex(e.ReviewAbort, "Claude request exceeded the review depth's max_model_tokens"):
                        e.claude_result(events, self.DEPTH, BUNDLE, "bundle", Path(tmp))
                else:
                    e.claude_result(events, self.DEPTH, BUNDLE, "bundle", Path(tmp))

    def test_claude_prompt_over_the_depth_allowance_aborts_before_launch(self):
        schema = len(json.dumps(e.OUTPUT_SCHEMA))
        with patch.object(e.subprocess, "run", side_effect=AssertionError("provider launched")):
            with self.assertRaisesRegex(e.InputLimitAbort, "Complete prompt exceeds the review depth's max_model_tokens"):
                e.run_claude(self.DEPTH, BUNDLE, "bundle", Path("/head"), prompt="x" * (self.LIMIT - schema + 1))
            with self.assertRaisesRegex(AssertionError, "provider launched"):
                e.run_claude(self.DEPTH, BUNDLE, "bundle", Path("/head"), prompt="x" * (self.LIMIT - schema))

    def test_codex_prompt_over_the_depth_allowance_aborts_before_launch(self):
        settings = dict(self.DEPTH, model="gpt-6.1-terra", provider="codex", passes=["callers"])
        schema = len(json.dumps(e.OUTPUT_SCHEMA))
        with tempfile.TemporaryDirectory() as tmp:
            home, workspace = Path(tmp) / "home", Path(tmp) / "work"
            home.mkdir()
            workspace.mkdir()
            with patch.object(e, "configure_codex"),                     patch.object(e, "codex_command", side_effect=AssertionError("provider launched")):
                with self.assertRaisesRegex(e.InputLimitAbort, "Codex prompt exceeds the review depth's max_model_tokens"):
                    e.run_codex(settings, EMPTY, "callers", Path(tmp), "/action", home, workspace,
                                prompt="x" * (self.LIMIT - schema + 1))
                with self.assertRaisesRegex(AssertionError, "provider launched"):
                    e.run_codex(settings, EMPTY, "callers", Path(tmp), "/action", home, workspace,
                                prompt="x" * (self.LIMIT - schema))


class VacuityTests(unittest.TestCase):
    def test_schema_and_receipt_negative_tests_fail_when_each_guard_is_neutralized(self):
        cases = (("validate_schema", "test_invalid_finding_schema_is_rejected"),
                 ("validate_receipt", "test_receipt_check_rejects_unsafe_opened_path"))
        for guard, method in cases:
            accept = (lambda data, **_: data["findings"]) if guard == "validate_schema" else (lambda *_, **__: [])
            with patch.object(e, guard, side_effect=accept):
                suite = unittest.TestSuite([ResultTests(method)])
                result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
            self.assertFalse(result.wasSuccessful(), guard + " mutant was not detected")
            self.assertTrue(result.failures, guard)
            print("Vacuity: neutralizing " + guard + " caused the negative test to fail")


class PRIntentContextTests(unittest.TestCase):
    def test_commit_log_keeps_bounded_prefix_of_a_long_body(self):
        from scripts.review_context import commit_log, MAX_COMMIT_LOG_BYTES
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            e.git(repo, "init", "-q", "-b", "main")
            e.git(repo, "config", "user.name", "t")
            e.git(repo, "config", "user.email", "t@example.invalid")
            e.git(repo, "commit", "--allow-empty", "-qm", "base outside selected range")
            base = e.git(repo, "rev-parse", "HEAD").strip()
            e.git(repo, "commit", "--allow-empty", "-qm", "important subject", "-m", "界" * 4000)
            head = e.git(repo, "rev-parse", "HEAD").strip()
            log = commit_log(repo, base, head)
            self.assertIn("important subject", log)
            self.assertNotIn("base outside selected range", log)
            self.assertTrue(log.endswith("...[truncated]"))
            self.assertLessEqual(len(log.encode("utf-8")), MAX_COMMIT_LOG_BYTES)
            e.git(repo, "config", "core.abbrev", "16")
            self.assertEqual(log, commit_log(repo, base, head))

    def test_tied_suggestions_prefer_the_committable_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            e.git(repo, "init", "-q", "-b", "main")
            e.git(repo, "config", "user.name", "t")
            e.git(repo, "config", "user.email", "t@example.invalid")
            (repo / "app.py").write_text("old\n", encoding="utf-8")
            e.git(repo, "add", "app.py")
            e.git(repo, "commit", "-qm", "base")
            base = e.git(repo, "rev-parse", "HEAD").strip()
            (repo / "app.py").write_text("new\n", encoding="utf-8")
            e.git(repo, "commit", "-qam", "head")
            head = e.git(repo, "rev-parse", "HEAD").strip()
            bundle = e.build_bundle(repo, head, base, POLICY)
            stale = finding(path="app.py", suggestion={"original": "old", "replacement": "fixed"})
            valid = finding(path="app.py", suggestion={"original": "new", "replacement": "fixed"})
            self.assertEqual([valid], e.merge_findings([[stale, valid]], bundle=bundle))
            self.assertEqual([valid], e.merge_findings([[valid, stale]], bundle=bundle))
            self.assertEqual([stale], e.merge_findings([[stale, dict(valid, confidence="low")]], bundle=bundle))

    def test_pr_intent_context_renders_verifies_offline_and_omits_when_tight(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            e.git(repo, "init", "-q", "-b", "main")
            e.git(repo, "config", "user.name", "t")
            e.git(repo, "config", "user.email", "t@example.invalid")
            (repo / "app.py").write_text("old\n", encoding="utf-8")
            e.git(repo, "add", "app.py")
            e.git(repo, "commit", "-qm", "base")
            base = e.git(repo, "rev-parse", "HEAD").strip()
            (repo / "app.py").write_text("new\n", encoding="utf-8")
            e.git(repo, "add", "app.py")
            e.git(repo, "commit", "-qm", "feat: tighten auth check")
            head = e.git(repo, "rev-parse", "HEAD").strip()

            bundle = e.build_bundle(
                repo, head, base, POLICY,
                pr_intent={"title": "Tighten auth", "body": "Reject empty tokens."},
            )
            self.assertIsNotNone(bundle["pr_context"])
            prompt = e.claude_prompt(bundle, "callers")
            self.assertIn("PR title: Tighten auth", prompt)
            self.assertIn("Reject empty tokens.", prompt)
            self.assertIn("feat: tighten auth check", prompt)

            # Tampering with stored pr_context.txt fails closed before inference.
            (bundle.store.directory / "pr_context.txt").write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(e.ReviewAbort, "Review store differs"):
                e.claude_prompt(bundle, "callers")

            # Tight budget omits optional PR intent cleanly instead of failing with InputLimitAbort.
            base_bundle = e.build_bundle(repo, head, base, POLICY)
            base_tokens = e.token_bound(e.claude_prompt(base_bundle, "callers")) + e.token_bound(json.dumps(e.OUTPUT_SCHEMA))
            tight = dict(POLICY, max_model_tokens=16_000 + base_tokens + 600, max_output_tokens=16_000)
            tiny = e.build_bundle(
                repo, head, base, tight,
                pr_intent={"title": "Tight", "body": "B" * 4000},
            )
            self.assertIsNone(tiny["pr_context"])
            self.assertNotIn("PR title: Tight", e.claude_prompt(tiny, "callers"))


if __name__ == "__main__":
    unittest.main()
