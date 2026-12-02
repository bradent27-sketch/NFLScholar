# NFLScholar: Project Rules

Fantasy football analytics app (Streamlit). Global preferences live in `~/.claude/CLAUDE.md`; this file adds the rules for this repo.

## Checkout
- **The canonical checkout is `E:\NFLScholar`.** Before model or data work, confirm the working directory, branch, and last commit. If you're anywhere else (a copy in my home folder, a download, a `*-claude-*` folder), stop and tell me. Worktrees under `.worktrees/` are fine.
- Run the app with `run_app.bat` or `streamlit run app.py` (see README.md). `HANDOFF.md` is large: grep it or read it in slices, never whole.

## Repo Safety
- **This repo is public.** Never commit licensed or paid data. `pff_imports/` and `rankings/` are off-limits: don't stage, add, or commit anything in them, and keep them in `.gitignore`. This is a standing rule, so don't ask me about it again.
- Known issue, pending my decision: earlier commits already track 434 files in `pff_imports/` and 3 in `rankings/`. Don't edit or re-commit them, and don't try to purge them from git history without my OK.
- Before every commit, check the staged file list (`git diff --cached --name-only`) for data files, secrets, and API keys.
- **Never delete, overwrite, or rewrite `data/ledger/`.** It's a durable record of real board builds that can't be rebuilt. Append only.
- **Never touch my own app running on port 2000.** Don't stop it, restart it, or bind to that port. Start test servers on a different port.
- Run heavy jobs (backtests, sweeps, simulations) **detached and one at a time**. The PC has 16 GB RAM and has run out of memory when jobs overlapped. Check that no other heavy job is running before you launch one.

## Model Change Rules
- **One named flag per change.** Every model change goes behind its own clearly named feature flag, so it can be tested and reverted in isolation. Never bundle changes.
- **Set the bar before the run.** Before any backtest or evaluation, write down the metric and the threshold that counts as a win, plus the baseline. Then run it and compare. Don't move the bar after seeing results.
- **`DEFAULT_FEATURES` changes only with my sign-off.** Propose the change with the evidence, then wait.
- **No model-plus-market blend.** Keep the model's output and market numbers separate; don't blend them into one projection.

## NFL Scope Assumptions
- **Week 18 is out of scope.** Don't model, tune, or evaluate on it.
- **Questionable players are assumed to play.**
