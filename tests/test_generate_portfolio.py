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


def test_unpublished_docs_are_not_advertised_as_live() -> None:
    run_generate()
    index = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    sites = (ROOT / "docs" / "projects" / "documentation-sites.md").read_text(
        encoding="utf-8"
    )
    projects = load_registry()
    unpublished = [
        p
        for p in projects
        if p.get("docs") and p.get("docs_status") == "pages_missing"
    ]
    for p in unpublished:
        url = p["docs"]
        assert f"]({url})" not in index
        assert f"[Documentation]({url})" not in sites
        assert url not in sites
    assert "Pages 404" not in sites
    assert "docs: pages_missing" not in index
    assert "[Embers of the Earth source](https://github.com/sempervent/embers-of-the-earth)" in index
    assert "[colony](https://github.com/sempervent/colony)" in index


def test_live_repaired_docs_are_present() -> None:
    run_generate()
    index = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    sites = (ROOT / "docs" / "projects" / "documentation-sites.md").read_text(
        encoding="utf-8"
    )
    assert 'id="anthropos"' in index
    anthropos_block = index.split('id="anthropos"', 1)[1].split("</div>", 1)[0]
    assert "docs: live" in anthropos_block
    assert "pages_missing" not in anthropos_block
    assert "[ANTHROPOS documentation](https://sempervent.github.io/anthropos/)" in index
    universe_block = index.split('id="universe"', 1)[1].split("</div>", 1)[0]
    assert "docs: live" in universe_block
    assert "returns 404" not in universe_block
    assert "[Universe documentation](https://sempervent.github.io/universe/)" in index
    mqtt_block = index.split('id="mqtt-comparison"', 1)[1].split("</div>", 1)[0]
    assert "docs: live" in mqtt_block
    assert "root_broken" not in mqtt_block
    assert "returns 404" not in mqtt_block
    assert "[MQTT Comparison documentation](https://sempervent.github.io/mqtt-comparison/)" in index
    assert "[Documentation](https://sempervent.github.io/universe/)" in sites
    assert "[Documentation](https://sempervent.github.io/anthropos/)" in sites
    assert "[Documentation](https://sempervent.github.io/mqtt-comparison/)" in sites


def test_wave3_live_docs_and_honest_product_status() -> None:
    run_generate()
    index = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    sites = (ROOT / "docs" / "projects" / "documentation-sites.md").read_text(
        encoding="utf-8"
    )
    projects = {p["slug"]: p for p in load_registry()}

    gi = projects["gi"]
    assert gi["language"] == "Python"
    assert gi["docs"] == "https://sempervent.github.io/gi/"
    gi_block = index.split('id="gi"', 1)[1].split("</div>", 1)[0]
    assert "*Python · Maintained*" in gi_block
    assert "Go ·" not in gi_block
    assert "[gi documentation](https://sempervent.github.io/gi/)" in index
    assert "[Documentation](https://sempervent.github.io/gi/)" in sites

    colony = projects["colony"]
    assert colony["docs_status"] == "live"
    assert colony["status"] == "historical"
    assert "Replay playback remains unverified" in colony["summary"]
    assert "returns 404" not in colony["summary"]
    assert "[Documentation](https://sempervent.github.io/colony/)" in index
    assert "[Documentation](https://sempervent.github.io/colony/)" in sites
    assert "Pages 404; [source](https://github.com/sempervent/colony)" not in sites

    embers = projects["embers-of-the-earth"]
    assert embers["docs_status"] == "live"
    assert embers["status"] == "experimental"
    assert "concept-stage" in embers["summary"]
    assert "incomplete" in embers["summary"]
    assert "returns 404" not in embers["summary"]
    embers_block = index.split('id="embers-of-the-earth"', 1)[1].split("</div>", 1)[0]
    assert "docs: live" in embers_block
    assert "pages_missing" not in embers_block
    assert "concept-stage" in embers_block
    assert "incomplete" in embers_block
    assert (
        "[Embers of the Earth documentation](https://sempervent.github.io/embers-of-the-earth/)"
        in index
    )
    assert "[Documentation](https://sempervent.github.io/embers-of-the-earth/)" in sites
    assert (
        "Pages 404; [source](https://github.com/sempervent/embers-of-the-earth)"
        not in sites
    )


def test_dead_public_source_urls_are_not_linked() -> None:
    run_generate()
    generated = []
    for rel in (
        "docs/projects/index.md",
        "docs/projects/documentation-sites.md",
        "docs/_generated/home-current-work.md",
    ):
        generated.append((ROOT / rel).read_text(encoding="utf-8"))
    joined = "\n".join(generated)
    for url in (
        "https://github.com/sempervent/cosmic-architect",
        "https://github.com/sempervent/genesis",
        "https://github.com/sempervent/thisisacasino",
    ):
        assert url not in joined
    assert "Cosmic Architect source" not in joined
    assert "Public GitHub source URL returned HTTP 404" in joined
