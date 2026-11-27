from ocrx import cfg, data


def _page(tmp_path, monkeypatch, gt_rows, annot_tokens):
    monkeypatch.setattr(cfg, "DATA", tmp_path)
    for part in ("gt", "annots"):
        (tmp_path / "text" / part).mkdir(parents=True)
    (tmp_path / "text" / "gt" / "p.txt").write_text(
        "".join(f"{t}\t1\t2\t3\t4\t0\t0\t0\tFont\tparagraph\n" for t in gt_rows)
    )
    (tmp_path / "text" / "annots" / "p.txt").write_text(
        "".join(f"{t}    1    2    3    2    3    4    1    4    Font    paragraph\n" for t in annot_tokens)
    )
    return {"category": "text", "sample_id": "p"}


def test_gt_accepts_ten_fields(tmp_path, monkeypatch):
    page = _page(tmp_path, monkeypatch, ["In", "the"], [])
    assert data.gt_text(page) == "In the"


def test_covered_is_gt_minus_annotation(tmp_path, monkeypatch):
    page = _page(tmp_path, monkeypatch, ["a", "b", "a", "c"], ["a", "c"])
    assert data.covered(page) == ["b", "a"]


def test_parse_meta():
    assert data.parse_meta("Black_Ink__0p5pct__1.tar_x") == {
        "occlusion_type": "Black_Ink",
        "occlusion_density": "0p5pct",
    }
    assert data.parse_meta("Sim__11.tar_x")["occlusion_density"] == "none"


def test_main_split_contains_legacy_sample():
    if not (cfg.DATA / "text" / "img").exists():
        return
    pages = data.all_pages()
    legacy = {p["sample_id"] for p in data.legacy_sample(pages)}
    main = {p["sample_id"] for p in data.load_split("main")}
    assert legacy <= main and len(main) == 2250
