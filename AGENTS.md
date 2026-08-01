# Agent notes

## Version control: jj, not git

This repo uses [Jujutsu](https://github.com/jj-vcs/jj) (`jj`) as its version
control system, backed by a non-colocated git repo in `.git` (no working `git`
CLI usage — do not run `git init`, `git add`, `git commit`, etc. here).

Working notes:

- There is no separate staging step — `jj` snapshots the working copy
  automatically. `jj status` shows pending changes against the current
  working-copy commit.
- The working-copy commit (`@`) is itself a real, mutable commit. Common flow:
  edit files, then `jj commit -m "..."` to describe the current change and
  start a new empty one on top, or `jj describe -m "..."` to set the message
  on `@` without moving on.
- `jj log` shows history. `jj diff` shows the working-copy diff.
- `.gitignore` is still respected (git backend), so ignore rules work as usual.
- No `main`/`master` branch exists yet — this repo has not been pushed to a
  remote. Don't assume branch names; check `jj log` / `jj bookmark list`
  before referencing one.

## Project shape

- `rspbr-core`: embeddable renderer library, no CLI/filesystem/windowing
  dependencies. This is the crate a future embedder (e.g. a Blender plugin)
  would depend on.
- `rspbr-cli`: thin CLI frontend over `rspbr-core`.
- `docs/pbrt-chapter-map.md`: tracks how this project's design maps to (and
  deliberately diverges from) pbrt-v4's book chapters. Check this before
  making structural decisions about scene representation, the integrator, or
  GPU dispatch design.
