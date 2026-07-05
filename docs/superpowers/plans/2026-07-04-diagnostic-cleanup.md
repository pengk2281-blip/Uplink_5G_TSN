# Diagnostic Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the repository self-contained by moving tested diagnostic helpers into tracked reproduction modules and archiving root-level temporary Fig.10 scripts.

**Architecture:** Add a small `reproduction.diagnostics` module for pure diagnostic helpers currently imported from untracked scripts. Update tests and CLI wrappers to use that module. Move obvious temporary root scripts into `scratch/2026-07-04-fig10-diagnostics/` instead of deleting them.

**Tech Stack:** Python standard library, `unittest`, existing `reproduction` package, PowerShell for safe file moves.

---

### Task 1: Extract Tested Diagnostic Helpers

**Files:**
- Create: `reproduction/diagnostics.py`
- Modify: `reproduction/__init__.py`
- Modify: `tests/test_paper_assumptions.py`
- Move/Modify: `tools/diagnostics/sweep_fig67_static_matrix.py`
- Move/Modify: `tools/diagnostics/diagnose_cmappo_dynamic_constraints.py`

- [ ] Change tests to import parser, aggregation, and ranking helpers from `reproduction.diagnostics`.
- [ ] Run the focused tests and confirm they fail because the module does not exist.
- [ ] Implement the pure helper functions in `reproduction/diagnostics.py`.
- [ ] Update CLI diagnostic wrappers to import the shared helpers.
- [ ] Run focused tests and full `tests` discovery.

### Task 2: Archive Root Fig.10 Scratch Scripts

**Files:**
- Move root-level temporary Fig.10 analysis scripts to `scratch/2026-07-04-fig10-diagnostics/`.
- Modify: `docs/PROJECT_STRUCTURE.md`

- [ ] Verify every source and destination path resolves inside the workspace.
- [ ] Move only scripts not imported by tests or reproduction docs as active CLI entrypoints.
- [ ] Update project structure docs to say archived Fig.10 diagnostics live under `scratch/`.
- [ ] Run `python -m unittest discover -s tests`.

### Task 3: Report Remaining Dirty State

**Files:**
- No required code changes.

- [ ] Summarize remaining tracked dirty files that need a separate decision.
- [ ] Summarize untracked diagnostics that are still retained because tests/docs depend on them.
