# CONSOLIDATIO A09 — s3-rust-data-portal (Blacklake Rust data portal)

## PR workflow runs (root cause)

| Finding | Detail |
|--------|--------|
| PR | [sempervent/s3-rust-data-portal#1](https://github.com/sempervent/s3-rust-data-portal/pull/1) (`docs-portfolio-wave1-2027` → `main`) |
| Symptom | `statusCheckRollup` empty; `gh run list` empty; Actions API `total_count: 0` workflows on default branch |
| Cause | `main` commit `cca3a23` removed `.github/workflows/` (“Delete .github/workflows directory”). GitHub only registers and runs `pull_request` workflows when the workflow file exists on the **default branch**. |
| Branch filters | `docs.yml` targets `pull_request` → `main` with path filters on `docs/**`, `mkdocs.yml`, `requirements-docs.txt` (PR touches those paths — filters are not the blocker). |
| Fix (no Pages settings change) | Restore `.github/workflows/docs.yml` on `main` with `mkdocs build --strict`; deploy steps remain gated to `push` on `main` only. |

## Local verification

- **Docs strict build:** `mkdocs build --strict` (see `roundtrip-checksums-*.txt` companion logs in this folder).
- **Disposable API round trip:** `scripts/disposable-api-roundtrip-evidence.sh` in the data-portal repo writes checksum evidence here.

Artifacts in this directory are generated evidence only — not deployed site content.