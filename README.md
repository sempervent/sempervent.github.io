# sempervent.github.io

Personal engineering site and technical writing, built with [MkDocs](https://www.mkdocs.org/) and [Material](https://squidfunk.github.io/mkdocs-material/), deployed to GitHub Pages.

## Local development

Use Python 3.11+ and install from `requirements.txt` (PyYAML, MkDocs, Material, plugins, pytest).

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/validate_projects.py
.venv/bin/python scripts/generate_portfolio.py
.venv/bin/mkdocs serve
```

Open `http://127.0.0.1:8000`.

### Production-like build

```bash
.venv/bin/python scripts/validate_projects.py
.venv/bin/python scripts/generate_portfolio.py
.venv/bin/mkdocs build --clean --strict
.venv/bin/python -m http.server 8765 --directory site --bind 127.0.0.1
```

Commit generated files under `docs/projects/` and `docs/_generated/` whenever `data/projects.yaml` changes. CI fails if regeneration was skipped.

## Project registry

`data/projects.yaml` is the single source of truth for portfolio cards on Home and Projects. Edit the registry, run `scripts/generate_portfolio.py`, then build. Do not hand-edit generated Markdown (banner at top marks generated files).

## Tests

```bash
.venv/bin/pytest -q
```

Includes registry validation, portfolio invariants, redirects, theme palette, and writing lint.

## Deployment

Pushes to `main` run `.github/workflows/deploy-mkdocs.yml` (validate, generate, pytest, strict build, Pages deploy). Pull requests run the same build and attach a downloadable `site/` artifact.

## License

See [LICENSE](LICENSE).