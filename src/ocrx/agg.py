"""Predictions -> results/tables/*.csv. All metrics are recomputed here from raw predictions."""

import json

import pandas as pd

from . import cfg, data, score
from .eng import ENGINES, KIND
from .run import pred_path, read_preds

GROUPS = {"by_category": ["category"], "by_type": ["category", "occlusion_type"], "by_density": ["occlusion_density"]}
QUALITY = ["cer", "wer", "prec", "rec", "f1"]


def page_table(pass_: str) -> pd.DataFrame:
    pages = {p["sample_id"]: p for p in data.load_split("main")}
    rows = []
    for name in ENGINES:
        for r in read_preds(pass_, name):
            if r["status"] != "ok":
                continue
            page = pages[r["sample_id"]]
            row = {
                **page,
                "engine": name,
                "spp": r["spp"],
                "batch": r["batch"],
                **score.recog(data.gt_text(page), r["prediction"]),
                "loop": score.looped(r["prediction"], r.get("n_tokens")),
            }
            if pass_ == "dmg":
                row["rcov"] = score.rcov(data.covered(page), r["prediction"])
            rows.append(row)
    return pd.DataFrame(rows)


def tlat() -> pd.Series:
    out = {}
    for name in ENGINES:
        p = pred_path("lat", name)
        if p.exists():
            out[name] = pd.Series([json.loads(line)["sec"] for line in p.open()]).mean()
    return pd.Series(out, name="tlat")


def main():
    cfg.TABLES.mkdir(parents=True, exist_ok=True)
    dmg = page_table("dmg")
    cln = page_table("cln")
    g = dmg.groupby("engine", sort=False)
    overall = g[QUALITY].mean()
    overall.insert(0, "n", g.size())
    for m in ("f1", "cer"):
        ci = g[m].apply(lambda s: score.ci95(s.tolist()))
        overall[f"{m}_lo"], overall[f"{m}_hi"] = ci.str[0], ci.str[1]
    overall["rcov"] = g["rcov"].mean()
    overall["loop"] = g["loop"].mean()
    overall["thru"] = g.size() / g["spp"].sum()
    overall = overall.join(tlat())
    if not cln.empty:
        paired = cln.merge(dmg, on=["engine", "sample_id"], suffixes=("_cln", ""))
        overall["dcost"] = paired.groupby("engine").apply(
            lambda d: score.dcost(d["f1_cln"], d["f1"]), include_groups=False
        )
        by_type = (
            paired.assign(dcost=paired["f1_cln"] - paired["f1"])
            .groupby(["engine", "category", "occlusion_type"])["dcost"]
            .agg(dcost="mean", n="size")
        )
        by_type.to_csv(cfg.TABLES / "dcost_by_type.csv")
    overall.insert(0, "kind", overall.index.map(KIND))
    overall.to_csv(cfg.TABLES / "overall.csv", float_format="%.4f")
    for name, keys in GROUPS.items():
        t = dmg.groupby(["engine", *keys])[QUALITY + ["rcov"]].mean()
        t.insert(0, "n", dmg.groupby(["engine", *keys]).size())
        t.to_csv(cfg.TABLES / f"{name}.csv", float_format="%.4f")
    print(overall.round(3).to_string())
