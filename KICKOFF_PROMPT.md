# Kickoff prompt — paste into the Antigravity agent panel (Planning mode)

You are working on the repository open in this workspace. Before doing anything:

1. Read `AGENTS.md`, `docs/SPEC.md`, `docs/TASKS.md`, and `docs/reference/legacy_handoff.md`.
2. Summarize back to me, in under 250 words, (a) what this project is, (b) the 5 most
   important problems in the legacy prototype, and (c) which items in SPEC §11 are
   still UNCONFIRMED. Do not write code yet.
3. Then start **Phase 0 only** from `docs/TASKS.md`. Produce an implementation plan
   artifact first and wait for my approval before changing any files.

Constraints: follow the golden rules in `AGENTS.md` (never fabricate numbers or
citations, never modify `legacy/`, ask before long runs or destructive commands).
When Phase 0 is finished, run `/verify`, then `/phase-report`, and stop.

---
## Follow-up prompt for each later phase (replace N)

Phase N-1 is approved. Re-read `docs/TASKS.md` Phase N and the relevant SPEC sections.
Produce an implementation plan artifact and wait for my approval. List any SPEC §11
decisions this phase depends on that are still UNCONFIRMED, and ask me to resolve them
first. When done, run `/verify` and `/phase-report`, then stop.
