---
name: research
description: Investigate a question against high-trust primary sources and report findings in the conversation or an approved project file. Use for evidence checks and literature or technical facts. Read-only and serial in this project.
---

## Project execution constraints (local override)

These constraints override any conflicting instruction in this skill.

- Work serially in the current session. Do not start a background agent, parallel researcher, or other worker.
- Read-only: do not modify code, configuration, goals, protocols, frozen evidence, or the Git state.
- Do not create or update a Markdown report unless the user explicitly approves the destination. Otherwise return the findings in the conversation.
- Cite local file paths and line numbers, and label each item as verified fact, hypothesis, or unknown.
- Project files and original experiment reports outrank secondary web summaries. Do not let a web claim override direct project evidence.
- Never run experiments, replay jobs, or training from this skill.

Spin up a **background agent** to do the research, so you keep working while it reads. Start it with a fresh context window.

Its job:

1. Investigate the question against **primary sources** (official docs, source code, specs, first-party APIs), not a secondary write-up of them. Follow every claim back to the source that owns it.
2. Write the findings to a single Markdown file, citing each claim's source.
3. Save it where the repo already keeps such notes; match the existing convention, and if there is none, put it somewhere sensible and say where.
