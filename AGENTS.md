# AGENTS.md — Agentic Security Game (package: `asg`)

## Mission
Upgrade a research prototype (fine-tuned YOLO26 thermal perception + a Stackelberg
security game for anti-poaching UAV patrols, trained/evaluated on BIRDSAI) into a
rigorous, reproducible, industrial-grade research codebase suitable for a
publication submission and a public portfolio.
**Rigor and honesty over feature count.**

## Read first, in this order
1. `docs/SPEC.md` — design, math, decisions, limitations
2. `docs/TASKS.md` — phased plan with acceptance criteria
3. `docs/reference/legacy_handoff.md` — description of the original prototype
Work on ONE phase at a time. Do not start a later phase unprompted.

## Golden rules (non-negotiable)
1. **Never fabricate.** No invented numbers, results, dataset statistics, plots or
   citations. Every number in a table, figure or README must come from a logged run
   (seed + config hash + git SHA) produced by code in this repo. If it has not been
   measured, write `TODO: not yet measured`.
2. **Never state a citation from memory as fact.** Put candidate references in
   `docs/references_to_verify.md`; the human verifies them.
3. **Report negative results honestly.** If the new method does not beat a baseline
   in some regime, say so and show it.
4. **Do not edit `legacy/`.** Port logic into `src/asg/`; keep originals untouched;
   add characterization tests that pin legacy behaviour before refactoring.
5. **Ask before:** downloads > 1 GB, any training or experiment run expected to take
   > 30 minutes, installing system-wide packages, deleting files, `git push`,
   touching anything outside this repo.
6. **Terminal safety:** never run destructive commands (`rm -rf`, `del /s`,
   `Remove-Item -Recurse -Force`, `git reset --hard`, `git clean -fd`, formatting
   disks) without explicit approval. Work only inside the repo folder.
7. **No hidden assumptions.** If the spec is ambiguous or a decision in
   `SPEC.md §11` is still `UNCONFIRMED`, stop and ask instead of choosing silently.
8. **No claims beyond the evidence.** Do not write "deployment ready", "state of the
   art", or "outperforms X" unless a logged experiment with statistics supports it.

## Environment
- Windows 10/11 + PowerShell, Python 3.10, virtual env in `venv/` (git-ignored).
- Use `pathlib.Path`; never hardcode `D:\` or any absolute path. Paths come from config.
- GPU: NVIDIA CUDA build of PyTorch for training; check `torch.cuda.is_available()`.
  All unit tests must also run CPU-only (CI has no GPU). Mark GPU tests `@pytest.mark.gpu`.
- Pin dependencies in `pyproject.toml` (+ lock file). Record versions in every run.

## Code standards
- Layout: `src/asg/<subpackage>/` (see SPEC §3). Public functions: type hints and
  Google-style docstrings that reference the SPEC section/equation they implement.
- Lint/format: `ruff` (lint + format). Types: `mypy` (strict on `game/` and `belief/`).
- Logging via `logging`/structlog; no `print` in library code.
- Config via Hydra YAML in `configs/`; no magic constants in code.
- Randomness: every stochastic function takes a `numpy.random.Generator` or seed;
  use `asg.utils.seed.set_seed`. Runs must be reproducible from (config, seed).
- Keep functions small and pure where possible; no global state.

## Testing standards
- `pytest` for every module; `hypothesis` property tests for the game solvers and the
  belief filter. CPU-only suite must finish in < 10 minutes.
- Solver correctness is verified three ways: LP vs ORIGAMI vs brute-force on small
  random games (see SPEC §7). Never merge solver changes without these passing.
- Add a regression test for every bug you fix.

## Experiment protocol
- Simulation experiments: >= 20 seeds; report mean with 95% bootstrap CI; paired
  Wilcoxon signed-rank tests with Holm correction for multiple comparisons; report
  effect sizes.
- Each run writes `results/<exp>/<timestamp>/{config.yaml,metrics.json,git_sha.txt,env.txt}`.
- Figures are produced ONLY by `make figures` from saved results (300 DPI PNG + vector
  PDF, colorblind-safe palette, labelled axes with units, CIs shown).
- Split BIRDSAI data **by video sequence**, never by frame (leakage).

## Git workflow
- Branch per phase: `phase-N-short-name`. Small commits, Conventional Commits
  (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`).
- Do not push or open PRs without approval. Tag phase completion `phase-N-done`.

## Definition of done (every phase)
- [ ] Acceptance criteria in `docs/TASKS.md` for the phase are all met
- [ ] `ruff`, `mypy`, `pytest` pass locally
- [ ] Docs updated (`docs/`, README, docstrings) and `CHANGELOG.md` entry added
- [ ] A **walkthrough** is produced (Artifact or `docs/walkthroughs/phase-N.md`) with:
      what was done / what was measured (with file paths to logs) / deviations from
      the spec / open questions / known risks
- [ ] Nothing in `legacy/` modified

## Communication
- At the start of each phase: produce an implementation plan and wait for approval.
- When blocked or uncertain: say what you tried, what you think is wrong, and what
  you need. Do not paper over problems.
- Explain non-obvious design choices briefly in the walkthrough; the human must be
  able to explain every part of the system to a professor or reviewer.
