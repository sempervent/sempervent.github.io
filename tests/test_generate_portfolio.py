"""Portfolio generation invariants."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def run_generate() -> bytes:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_portfolio.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return (ROOT / "docs" / "projects" / "index.md").read_bytes()


def load_registry() -> list[dict]:
    data = yaml.safe_load((ROOT / "data" / "projects.yaml").read_text(encoding="utf-8"))
    return data["projects"]


def test_one_card_per_slug_with_stable_ids() -> None:
    run_generate()
    index = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    projects = load_registry()
    historical = frozenset({"historical", "archived"})
    for p in projects:
        slug = p["slug"]
        if p.get("status") in historical and not p.get("featured"):
            assert p["name"] in index
            continue
        assert f'id="{slug}"' in index, slug
    card_count = len(re.findall(r'<div class="project-card" id="', index))
    expected_cards = len(
        [
            p
            for p in projects
            if p.get("featured") or p.get("status") not in historical
        ]
    )
    assert card_count == expected_cards


def test_byte_identical_regeneration() -> None:
    first = run_generate()
    second = run_generate()
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()


def test_home_current_work_subset() -> None:
    run_generate()
    projects = load_registry()
    current_slugs = {p["slug"] for p in projects if p.get("current")}
    body = (ROOT / "docs" / "_generated" / "home-current-work.md").read_text(encoding="utf-8")
    for slug in current_slugs:
        assert f'id="{slug}"' in body, slug


def test_generated_frontmatter_does_not_leak() -> None:
    run_generate()
    snippet = (ROOT / "docs" / "_generated" / "home-current-work.md").read_text(encoding="utf-8")
    assert not snippet.lstrip().startswith("---")
    assert "hide:" not in snippet
    for rel in ("docs/projects/index.md", "docs/projects/documentation-sites.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert text.startswith("---\n"), rel
        assert "hide:" in text.split("---", 2)[1]


def test_parqonaut_accessible_buttons() -> None:
    run_generate()
    text = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    assert "PARQONAUT documentation" in text
    assert "PARQONAUT source" in text
    assert "card_title" not in text


def test_blacklake_variants_distinct() -> None:
    run_generate()
    index = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    assert 'id="blacklake-python"' in index
    assert 'id="s3-rust-data-portal"' in index