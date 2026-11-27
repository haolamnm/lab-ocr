"""ocrx <cmd>: the only entry point."""

import argparse

from . import __version__, cfg


def main():
    ap = argparse.ArgumentParser(prog="ocrx")
    ap.add_argument("--version", action="version", version=f"ocrx {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download OPRB test parts into data/raw")
    f.add_argument("parts", nargs="+", choices=["img", "gt", "img_gt", "annots"])
    f.add_argument("--split", help="extract only pages in this split")
    sub.add_parser("split", help="write splits/{main,cln,lat}.csv")
    r = sub.add_parser("run", help="transcribe a split with one engine (resumable)")
    r.add_argument("engine")
    r.add_argument("--pass", dest="pass_", choices=cfg.PASSES, default="dmg")
    r.add_argument("--limit", type=int)
    t = sub.add_parser("lat", help="batch-1 latency on splits/lat.csv")
    t.add_argument("engine")
    pr = sub.add_parser("probe", help="batch-1 vs batched speed and output match on lat pages")
    pr.add_argument("engine")
    pr.add_argument("-n", type=int, default=32)
    sub.add_parser("agg", help="recompute every metric into results/tables")
    a = ap.parse_args()

    if a.cmd == "fetch":
        from .data import download, load_split

        download(a.parts, {p["sample_id"] for p in load_split(a.split)} if a.split else None)
    elif a.cmd == "split":
        from .data import make_splits

        make_splits()
    elif a.cmd == "run":
        from .run import run

        run(a.engine, a.pass_, "cln" if a.pass_ == "cln" else "main", a.limit)
    elif a.cmd == "lat":
        from .run import lat

        lat(a.engine)
    elif a.cmd == "probe":
        from .run import probe

        probe(a.engine, a.n)
    elif a.cmd == "agg":
        from .agg import main as agg

        agg()


if __name__ == "__main__":
    main()
