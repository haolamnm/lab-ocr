"""OPRB test set: download, page pairing, ground truth, and the committed splits."""

import csv
import random
import re
import tarfile
from collections import defaultdict
from pathlib import Path

from . import cfg

FIELDS = ["category", "sample_id", "occlusion_type", "occlusion_density"]


# ---------------------------------------------------------------- download
def download(parts=("img", "gt"), only_ids=None):
    """Fetch test/<cat>/<part>.tar.gz from the Hub and extract basenames only (archive paths
    are never trusted). parts: any of img, gt, img_gt (clean pages), annots (occluded boxes).
    only_ids: optional set of sample_ids to extract (keeps disk use small for img_gt)."""
    from huggingface_hub import hf_hub_download

    for cat in cfg.CATEGORIES:
        for part in parts:
            dest = cfg.DATA / cat / part
            dest.mkdir(parents=True, exist_ok=True)
            arc = hf_hub_download(cfg.HF_REPO, f"test/{cat}/{part}.tar.gz", repo_type="dataset")
            n = 0
            with tarfile.open(arc, "r:gz") as t:
                for m in t:
                    name = Path(m.name).name
                    if not m.isfile() or name.startswith(".") or not name.endswith((".jpg", ".png", ".txt")):
                        continue
                    if only_ids is not None and Path(name).stem not in only_ids:
                        continue
                    target = dest / name
                    src = t.extractfile(m)
                    if src is not None and not target.exists():
                        target.write_bytes(src.read())
                    n += 1
            print(f"{cat}/{part}: {n} files", flush=True)


# ---------------------------------------------------------------- pages
def parse_meta(stem: str) -> dict:
    """OPRB file names: <OcclusionType>__<density>__<docbank id>; Sim and Through_Stamp have no density."""
    parts = stem.split("__", 2)
    dens = parts[1] if len(parts) > 1 and re.fullmatch(r"\d+p\d+pct", parts[1]) else "none"
    return {"occlusion_type": parts[0], "occlusion_density": dens}


def all_pages() -> list[dict]:
    pages = []
    for cat in cfg.CATEGORIES:
        imgs = {p.stem for p in (cfg.DATA / cat / "img").glob("*.jpg")}
        gts = {p.stem for p in (cfg.DATA / cat / "gt").glob("*.txt")}
        pages += [{"category": cat, "sample_id": s, **parse_meta(s)} for s in sorted(imgs & gts)]
    return pages


def image_path(page: dict, kind: str = "dmg") -> Path:
    part = {"dmg": "img", "cln": "img_gt"}[kind]
    return cfg.DATA / page["category"] / part / f"{page['sample_id']}.jpg"


def gt_path(page: dict) -> Path:
    return cfg.DATA / page["category"] / "gt" / f"{page['sample_id']}.txt"


# ---------------------------------------------------------------- ground truth
def gt_tokens(page: dict) -> list[str]:
    """DocBank rows: token, x0, y0, x1, y1, R, G, B, font, label (10 tab fields).
    The course starter notebook required >= 11 fields, which drops every row."""
    with open(gt_path(page), encoding="utf-8-sig", errors="replace") as f:
        rows = (line.rstrip("\r\n").split("\t") for line in f)
        return [fs[0].strip() for fs in rows if len(fs) >= 10 and fs[0].strip()]


def gt_text(page: dict) -> str:
    return " ".join(gt_tokens(page))


def read_annots(path) -> list[str]:
    """Tokens of OPRB's occluded-page annotation (space-separated: token, 8 quad coords, font, label)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return [" ".join(fs[:-10]) for fs in (line.split() for line in f) if len(fs) >= 11]


def covered(page: dict) -> list[str]:
    """GT tokens missing from the occluded annotation. The annotation is always an in-order
    subsequence of the GT (checked on the main split), so a greedy walk recovers the gap."""
    visible = iter(read_annots(cfg.DATA / page["category"] / "annots" / f"{page['sample_id']}.txt"))
    nxt, out = next(visible, None), []
    for tok in gt_tokens(page):
        if tok == nxt:
            nxt = next(visible, None)
        else:
            out.append(tok)
    if nxt is not None:
        raise ValueError(f"annotation is not a subsequence of GT: {page['sample_id']}")
    return out


# ---------------------------------------------------------------- splits
def _stratified(pages, n, key, rng):
    """Proportional allocation over groups of `key`, largest remainder, then random within group."""
    groups = defaultdict(list)
    for p in pages:
        groups[key(p)].append(p)
    total = len(pages)
    quota = {g: n * len(v) / total for g, v in groups.items()}
    alloc = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: quota[g] - alloc[g], reverse=True)[: n - sum(alloc.values())]:
        alloc[g] += 1
    out = []
    for g in sorted(groups):
        out += rng.sample(sorted(groups[g], key=lambda p: p["sample_id"]), alloc[g])
    return out


def legacy_sample(pages) -> list[dict]:
    """The first 1,000-page sample (uniform, seed 42) that the Mac run used."""
    return random.Random(cfg.SEED).sample(pages, cfg.LEGACY_SAMPLE_SIZE)


def main_sample(pages) -> list[dict]:
    """25% per category, built as a superset of the legacy sample so finished runs count."""
    legacy = {p["sample_id"] for p in legacy_sample(pages)}
    rng = random.Random(cfg.SEED + 1)
    out = []
    for cat in cfg.CATEGORIES:
        pool = [p for p in pages if p["category"] == cat]
        target = round(len(pool) * cfg.SAMPLE_FRACTION)
        keep = [p for p in pool if p["sample_id"] in legacy]
        rest = sorted((p for p in pool if p["sample_id"] not in legacy), key=lambda p: p["sample_id"])
        out += keep + rng.sample(rest, target - len(keep))
    return sorted(out, key=lambda p: (p["category"], p["sample_id"]))


def make_splits():
    pages = all_pages()
    assert len(pages) == 9000, f"expected 9,000 paired test pages, found {len(pages)}"
    main = main_sample(pages)
    key = lambda p: (p["category"], p["occlusion_type"])  # noqa: E731
    cln = _stratified(main, cfg.CLN_SIZE, key, random.Random(cfg.SEED + 2))
    lat = _stratified(main, cfg.LAT_SIZE, key, random.Random(cfg.SEED + 3))
    cfg.SPLITS.mkdir(parents=True, exist_ok=True)
    for name, rows in [("main", main), ("cln", cln), ("lat", lat)]:
        write_split(name, rows)
        print(f"splits/{name}.csv: {len(rows)} pages", flush=True)


def write_split(name, rows):
    rows = sorted(rows, key=lambda p: (p["category"], p["sample_id"]))
    with open(cfg.SPLITS / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_split(name: str) -> list[dict]:
    with open(cfg.SPLITS / f"{name}.csv") as f:
        return list(csv.DictReader(f))
