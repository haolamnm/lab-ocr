"""OPRB test pages, ground truth, and the frozen splits."""

import csv
import random
import re
import tarfile
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal, get_args

from . import cfg

Category = Literal["text", "nontext"]
Pass = Literal["dmg", "cln"]
Split = Literal["main", "cln", "lat"]
Part = Literal["img", "gt", "img_gt", "annots"]

CATEGORIES: tuple[Category, ...] = get_args(Category)
PASSES: tuple[Pass, ...] = get_args(Pass)
PARTS: tuple[Part, ...] = get_args(Part)


@dataclass(frozen=True, slots=True)
class Page:
    category: Category
    sample_id: str
    occlusion_type: str
    occlusion_density: str

    @classmethod
    def parse(cls, category: Category, stem: str) -> "Page":
        """Stem: <type>__<density>__<docbank id>; Sim and Through_Stamp pages have no density."""
        kind, rest = stem.split("__", 1)
        dens = rest.split("__", 1)[0]
        return cls(category, stem, kind, dens if re.fullmatch(r"\d+p\d+pct", dens) else "none")

    def file(self, part: Part) -> Path:
        ext = "jpg" if part in ("img", "img_gt") else "txt"
        return cfg.DATA / self.category / part / f"{self.sample_id}.{ext}"

    def image(self, pass_: Pass = "dmg") -> Path:
        return self.file("img" if pass_ == "dmg" else "img_gt")

    def gt_tokens(self) -> list[str]:
        """DocBank rows have 10 tab fields; the starter notebook required 11 and read nothing."""
        with self.file("gt").open(encoding="utf-8-sig", errors="replace") as f:
            rows = (line.rstrip("\r\n").split("\t") for line in f)
            return [r[0].strip() for r in rows if len(r) >= 10 and r[0].strip()]

    def gt_text(self) -> str:
        return " ".join(self.gt_tokens())

    def visible_tokens(self) -> list[str]:
        """OPRB occluded annotation: space-separated token, 8 quad coords, font, label."""
        with self.file("annots").open(encoding="utf-8", errors="replace") as f:
            return [" ".join(r[:-10]) for r in (line.split() for line in f) if len(r) >= 11]

    def covered(self) -> list[str]:
        """GT tokens the occluded annotation drops; it is always an in-order subsequence of the GT."""
        visible = iter(self.visible_tokens())
        nxt, out = next(visible, None), []
        for tok in self.gt_tokens():
            if tok == nxt:
                nxt = next(visible, None)
            else:
                out.append(tok)
        if nxt is not None:
            raise ValueError(f"annotation is not a subsequence of GT: {self.sample_id}")
        return out


def download(parts: Iterable[Part], only: set[str] | None = None) -> None:
    """Extract basenames only; archive paths are never trusted."""
    from huggingface_hub import hf_hub_download

    for cat in CATEGORIES:
        for part in parts:
            dest = cfg.DATA / cat / part
            dest.mkdir(parents=True, exist_ok=True)
            arc = hf_hub_download(cfg.HF_REPO, f"test/{cat}/{part}.tar.gz", repo_type="dataset")
            n = 0
            with tarfile.open(arc, "r:gz") as tar:
                for m in tar:
                    name = Path(m.name).name
                    if not m.isfile() or name.startswith(".") or (only is not None and Path(name).stem not in only):
                        continue
                    src = tar.extractfile(m)
                    if src is not None and not (dest / name).exists():
                        (dest / name).write_bytes(src.read())
                    n += 1
            print(f"{cat}/{part}: {n} files", flush=True)


def all_pages() -> list[Page]:
    pages = []
    for cat in CATEGORIES:
        imgs = {p.stem for p in (cfg.DATA / cat / "img").glob("*.jpg")}
        gts = {p.stem for p in (cfg.DATA / cat / "gt").glob("*.txt")}
        pages += [Page.parse(cat, s) for s in sorted(imgs & gts)]
    return pages


def legacy_sample(pages: list[Page]) -> list[Page]:
    """The first 1,000-page sample, used by the Mac run."""
    return random.Random(cfg.SEED).sample(pages, cfg.LEGACY_SIZE)


def main_sample(pages: list[Page]) -> list[Page]:
    """25% per category, as a superset of the legacy sample."""
    legacy = {p.sample_id for p in legacy_sample(pages)}
    rng = random.Random(cfg.SEED + 1)
    out: list[Page] = []
    for cat in CATEGORIES:
        pool = [p for p in pages if p.category == cat]
        keep = [p for p in pool if p.sample_id in legacy]
        rest = [p for p in pool if p.sample_id not in legacy]
        out += keep + rng.sample(rest, round(len(pool) * cfg.SAMPLE_FRACTION) - len(keep))
    return out


def stratified(pages: list[Page], n: int, key: Callable[[Page], Hashable], seed: int) -> list[Page]:
    """Proportional allocation per group (largest remainder), then uniform within each group."""
    groups: dict[Hashable, list[Page]] = defaultdict(list)
    for p in sorted(pages, key=lambda p: p.sample_id):
        groups[key(p)].append(p)
    quota = {g: n * len(v) / len(pages) for g, v in groups.items()}
    alloc = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: quota[g] - alloc[g], reverse=True)[: n - sum(alloc.values())]:
        alloc[g] += 1
    rng = random.Random(seed)
    return [p for g in sorted(groups, key=str) for p in rng.sample(groups[g], alloc[g])]


def make_splits() -> None:
    pages = all_pages()
    if len(pages) != 9000:
        raise RuntimeError(f"expected 9,000 paired test pages, found {len(pages)}")
    main = main_sample(pages)
    strata = lambda p: (p.category, p.occlusion_type)  # noqa: E731
    splits: dict[Split, list[Page]] = {
        "main": main,
        "cln": stratified(main, cfg.CLN_SIZE, strata, cfg.SEED + 2),
        "lat": stratified(main, cfg.LAT_SIZE, strata, cfg.SEED + 3),
    }
    cfg.SPLITS.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (cfg.SPLITS / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[x.name for x in fields(Page)])
            w.writeheader()
            w.writerows(asdict(p) for p in sorted(rows, key=lambda p: (p.category, p.sample_id)))
        print(f"splits/{name}.csv: {len(rows)} pages", flush=True)


def load_split(name: Split) -> list[Page]:
    with (cfg.SPLITS / f"{name}.csv").open() as f:
        return [Page(**row) for row in csv.DictReader(f)]  # ty: ignore[invalid-argument-type]
