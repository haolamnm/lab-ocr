from pathlib import Path

import pytest

from ocrx import cfg, data
from ocrx.data import Page


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Page:
    monkeypatch.setattr(cfg, "DATA", tmp_path)
    for part in ("gt", "annots"):
        (tmp_path / "text" / part).mkdir(parents=True)
    return Page("text", "p", "Black_Ink", "0p5pct")


def write(page: Page, gt: list[str], visible: list[str]) -> None:
    page.file("gt").write_text("".join(f"{t}\t1\t2\t3\t4\t0\t0\t0\tFont\tparagraph\n" for t in gt))
    page.file("annots").write_text("".join(f"{t}    1 2 3 2 3 4 1 4    Font    paragraph\n" for t in visible))


def test_gt_accepts_ten_fields(page: Page):
    write(page, ["In", "the"], [])
    assert page.gt_text() == "In the"


def test_covered_is_gt_minus_annotation(page: Page):
    write(page, ["a", "b", "a", "c"], ["a", "c"])
    assert page.covered() == ["b", "a"]


def test_parse():
    assert Page.parse("text", "Black_Ink__0p5pct__1.tar_x") == Page(
        "text", "Black_Ink__0p5pct__1.tar_x", "Black_Ink", "0p5pct"
    )
    assert Page.parse("text", "Sim__11.tar_x").occlusion_density == "none"


@pytest.mark.skipif(not (cfg.DATA / "text" / "img").exists(), reason="needs OPRB data")
def test_main_split_contains_legacy_sample():
    legacy = {p.sample_id for p in data.legacy_sample(data.all_pages())}
    main = {p.sample_id for p in data.load_split("main")}
    assert legacy <= main and len(main) == 2250
