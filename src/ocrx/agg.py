"""Recompute every metric from raw predictions into results/tables/*.csv."""

from dataclasses import asdict

import pandas as pd

from . import cfg, score
from .data import Pass
from .eng import ENGINES
from .run import read, read_lat

QUALITY = ["cer", "wer", "prec", "rec", "f1"]
GROUPS = {"by_category": ["category"], "by_type": ["category", "occlusion_type"], "by_density": ["occlusion_density"]}


def pages(pass_: Pass) -> pd.DataFrame:
    rows = []
    for name in ENGINES:
        for p in read(pass_, name):
            if p.status != "ok" or p.text is None:
                continue
            row = asdict(p.page) | asdict(score.recog(p.page.gt_text(), p.text))
            row |= {"engine": name, "spp": p.spp, "loop": score.looped(p.text, p.n_tokens)}
            if pass_ == "dmg":
                row["rcov"] = score.rcov(p.page.covered(), p.text)
                row["rvis"] = score.rcov(p.page.visible_tokens(), p.text)
                row["box"] = score.boxed(p.text)
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    cfg.TABLES.mkdir(parents=True, exist_ok=True)
    dmg, cln = pages("dmg"), pages("cln")
    g = dmg.groupby("engine", sort=False)
    t = g[QUALITY].mean()
    t.insert(0, "n", g.size())
    t.insert(0, "kind", [ENGINES[e].kind for e in t.index])
    for m in ("f1", "cer"):
        ci = g[m].apply(lambda s: score.ci95(s))
        t[f"{m}_lo"], t[f"{m}_hi"] = ci.str[0], ci.str[1]
    t["rcov"] = g["rcov"].mean()
    t["rvis"] = g["rvis"].mean()
    t["box"] = g["box"].mean()
    t["loop"] = g["loop"].mean()
    t["thru"] = g.size() / g["spp"].sum()
    t["tlat"] = pd.Series({e: sum(x.sec for x in r) / len(r) for e in ENGINES if (r := read_lat(e))})
    if not cln.empty:
        paired = cln.merge(dmg, on=["engine", "sample_id"], suffixes=("_cln", ""))
        paired["dcost"] = paired["f1_cln"] - paired["f1"]
        t["dcost"] = paired.groupby("engine")["dcost"].mean()
        t["f1_cln"] = paired.groupby("engine")["f1_cln"].mean()
        t["f1_pair"] = paired.groupby("engine")["f1"].mean()
        paired.groupby(["engine", "category", "occlusion_type"])["dcost"].agg(dcost="mean", n="size").to_csv(
            cfg.TABLES / "dcost_by_type.csv"
        )
    t.to_csv(cfg.TABLES / "overall.csv", float_format="%.4f")
    for name, keys in GROUPS.items():
        gg = dmg.groupby(["engine", *keys])
        by = gg[[*QUALITY, "rcov"]].mean()
        by.insert(0, "n", gg.size())
        by.to_csv(cfg.TABLES / f"{name}.csv", float_format="%.4f")
    print(t.round(3).to_string())
