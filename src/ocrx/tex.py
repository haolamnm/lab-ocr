"""LaTeX tables for report/main.tex from results/tables/*.csv and the splits."""

import pandas as pd

from . import cfg
from .data import load_split

OUT = cfg.ROOT / "report" / "tab"
NAMES = {
    "tess": "Tesseract 5",
    "easyocr": "EasyOCR",
    "doctr": "docTR",
    "got20": "GOT-OCR2.0",
    "smolvlm": "SmolVLM-500M",
    "qwen20vl": "Qwen2-VL-2B",
    "qwen25vl": "Qwen2.5-VL-3B",
}
TYPES = {
    "Black_Ink": "Ink",
    "Sim": "Scribble",
    "Through_Dust": "Dust",
    "Through_Stamp": "Stamp",
    "White_Burnt": "Burn",
    "White_Whitener": "Whitener",
}


def num(v: float, d: int = 3) -> str:
    return "--" if pd.isna(v) else f"{v:.{d}f}"


def write(name: str, rows: list[str]) -> None:
    (OUT / f"{name}.tex").write_text("\n".join(rows) + "\n")


def data() -> None:
    main = pd.DataFrame([{"category": p.category, "type": p.occlusion_type} for p in load_split("main")])
    words = [len(p.gt_tokens()) for p in load_split("main")]
    m = main.pivot_table(index="type", columns="category", aggfunc="size", fill_value=0)
    rows = [rf"{TYPES.get(str(t), t)} & {r.get('text', 0)} & {r.get('nontext', 0)} \\" for t, r in m.iterrows()]
    rows.append(rf"\midrule Total & {(main.category == 'text').sum()} & {(main.category == 'nontext').sum()} \\")
    write("data", rows)
    (OUT / "words.tex").write_text(f"{sum(words) / len(words):.0f}")


def overall(t: pd.DataFrame) -> None:
    rows = []
    for e, r in t.iterrows():
        rows.append(
            f"{NAMES[str(e)]} & {num(r.cer)} & {num(r.wer)} & {num(r.prec)} & {num(r.rec)} & "
            rf"\textbf{{{num(r.f1)}}} {{\scriptsize[{num(r.f1_lo, 2)},{num(r.f1_hi, 2)}]}} & "
            rf"{num(r.tlat, 2)} & {num(r.thru, 1)} \\"
        )
    write("overall", rows)


def extra(t: pd.DataFrame) -> None:
    rows = [
        f"{NAMES[str(e)]} & {num(r.f1_cln)} & {num(r.dcost)} & {num(r.rcov)} & {num(r.rvis)} & "
        rf"{num(100 * r['loop'], 1)} & {num(100 * r.box, 1)} \\"
        for e, r in t.iterrows()
    ]
    write("extra", rows)


def types(b: pd.DataFrame) -> None:
    f = b.pivot_table(index="engine", columns=["category", "occlusion_type"], values="f1")
    cols = list(f.columns)
    head = " & ".join(rf"\rotatebox{{70}}{{{TYPES.get(str(c[1]), c[1])}{'' if c[0] == 'text' else '*'}}}" for c in cols)
    rows = [rf"Model & {head} \\", r"\midrule"]
    for e in NAMES:
        if e in f.index:
            rows.append(f"{NAMES[e]} & " + " & ".join(num(f.loc[e, c], 2) for c in cols) + r" \\")
    write("types", rows)
    (OUT / "ncols.tex").write_text(str(len(cols)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(cfg.TABLES / "overall.csv", index_col="engine")
    t = t.reindex([e for e in NAMES if e in t.index])
    data()
    overall(t)
    extra(t)
    types(pd.read_csv(cfg.TABLES / "by_type.csv"))
    print(f"tables in {OUT}")
