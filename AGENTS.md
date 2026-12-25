# agent-review contributor instructions

## Verification layers (do not conflate them)

1. **Offline unit and contract suite (every PR):**
   ```bash
   python -m unittest discover -s scripts -p 'test_*.py' -q
   ```
2. **Mocked native CLI dry run (every engine/CLI/prompt change):**
   ```bash
   python scripts/test_provider_dry_run.py --claude "$(command -v claude)"
   ```
   This runs the real restricted CLI against a local stub HTTP server. It verifies CLI flags, tool restrictions, schema validation, and billing fallback without calling a live model.
3. **Real live end-to-end proof (required for meaningful engine, prompt, model, CLI pin, workflow, or publication changes, and before repinning consumer repos):**
   ```bash
   python scripts/live_e2e_proof.py --claude "$(command -v claude)"
   ```
   Pass `--use-local-claude-config` when testing locally with the workstation's configured Claude CLI credentials instead of an exported `ANTHROPIC_API_KEY`. This script runs real model inference through `review_jobs.prepare`, `review_jobs.infer`, `review_jobs.publish_review`, `review_jobs.finalize`, and `review_jobs.reconstruct_root` on a controlled disposable Git fixture with zero live GitHub writes and zero secret output.
   - Skip paid live reruns for trivial docs-only or test-only edits.
   - Always report live proof results separately from mocked dry-run and Actions CI results.
4. **Hosted Actions checks and consumer pin rollout:**
   - All PR CI jobs (`CI/unit`, `CI/native-codex`, `CI/codex-multisession-proof`) must pass on the exact reviewed head.
   - Never update consumer repository pins (`pipelock`, `agent-egress-bench`, `pipelock-rules`, `agent-evidence-levels`, `pipelab.org`) until the engine PRs are merged, verified on `main`, and covered by real live end-to-end proof.
