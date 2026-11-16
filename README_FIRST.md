# READ ME FIRST — pre-flight checklist (for you, not for the agent)

## A. Before you open Antigravity (about 1 hour)
- [ ] **Back up and version-control** `D:\agentic-security-game`: `git init` (if needed), commit everything, tag `v0-handoff`, and also zip a copy somewhere else. Agents edit files and run commands; you want an undo button.
- [ ] Put the original handoff PDF in `docs/reference/legacy_handoff.pdf`.
- [ ] Create a `legacy/` folder and copy your current scripts into it (leave the originals where they are for now; the agent will restructure around `legacy/`).
- [ ] **Check the data exists on disk**: BIRDSAI downloaded from its official source (read its license), and note the folder location. The agent cannot do this for you reliably.
- [ ] Verify your trained weights file exists (`best.pt`) and note the path.
- [ ] Check your GPU: run `nvidia-smi` and note GPU model and VRAM. Your handoff lists a CPU-only PyTorch build, so the agent will need to install a CUDA build.
- [ ] Confirm Python 3.10 and git are installed; run `git --version`.
- [ ] Create a GitHub (private) repo if you want CI and a portfolio link; don't let the agent push until you say so.

## B. Decisions only you can make (SPEC §11)
Open `docs/SPEC.md` §11 and change UNCONFIRMED to CONFIRMED (or edit the default) for:
grid sizes, resource count, primary attacker model, payoff mapping, **target venue and deadline**, compute budget, repo license, and how you will disclose AI assistance.
Ask your professor (one email): (1) which venue/format they expect, (2) whether using AI coding agents is allowed and how to disclose it, (3) whether they want a simulation-only evaluation or need real-world data.

## C. Verify these items yourself
- [ ] **GUARDSS**: I could not verify this reference. Find the exact paper and put it in `docs/references_to_verify.md`. If you cannot find it, rename the baseline and drop the claim.
- [ ] Every reference in SPEC §13 before it goes into any paper or slide.

## D. Set up Antigravity
1. Open the repo folder as the workspace (File > Open Folder).
2. Copy this pack into the repo root so you have: `AGENTS.md`, `docs/SPEC.md`, `docs/TASKS.md`, `docs/reference/legacy_handoff.md`, `.agents/workflows/*.md`. (`AGENTS.md` at the root is read as a project rule; Antigravity's own docs describe `.agents/rules` and `.agents/workflows`; older `.agent/` folders are still supported. UI labels change between versions, so check the current docs if something differs.)
3. Keep the agent in a **review-driven mode** (not fully autonomous) and set terminal commands to require approval until you trust the behaviour.
4. Open the agent panel in Planning mode, paste `KICKOFF_PROMPT.md`, and read the plan artifact before approving.
5. Use **one phase per conversation**. Use Manager view for parallel agents only on independent tasks (e.g. docs vs tests), never two agents editing the same files.
6. Start a fresh branch per phase, commit often, and run `/verify` and `/phase-report` at each phase end.

## E. Your own responsibilities (what makes the project yours)
- **Read every walkthrough and understand every equation.** Your professor will ask why the likelihood ratio is formed that way, what SSE means, and why you used SUQR. Keep a notebook of "what I changed my mind about".
- **Re-run key experiments yourself** and look at raw outputs; agents can write plausible-looking but wrong code. Treat the agent like a fast junior engineer.
- Keep the AI-use disclosure honest and aligned with your university and venue policy.
- Paste each phase walkthrough back here if you want an independent review before moving on.
