import argparse

from . import __version__


def main() -> None:
    from .data import PARTS, PASSES

    ap = argparse.ArgumentParser(prog="ocrx")
    ap.add_argument("--version", action="version", version=f"ocrx {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download OPRB test parts into data/raw")
    f.add_argument("parts", nargs="+", choices=PARTS)
    f.add_argument("--split", choices=["main", "cln", "lat"], help="extract only pages in this split")
    sub.add_parser("split", help="write splits/{main,cln,lat}.csv")
    r = sub.add_parser("run", help="transcribe a split with one engine (resumable)")
    r.add_argument("engine")
    r.add_argument("--pass", dest="pass_", choices=PASSES, default="dmg")
    r.add_argument("--limit", type=int)
    sub.add_parser("lat", help="batch-1 latency on splits/lat.csv").add_argument("engine")
    pr = sub.add_parser("probe", help="batch-1 vs batched speed and output match")
    pr.add_argument("engine")
    pr.add_argument("-n", type=int, default=32)
    sub.add_parser("agg", help="recompute every metric into results/tables")
    sub.add_parser("fig", help="draw report figures from results/tables")
    sub.add_parser("tex", help="write report tables from results/tables")
    a = ap.parse_args()

    match a.cmd:
        case "fetch":
            from .data import download, load_split

            download(a.parts, {p.sample_id for p in load_split(a.split)} if a.split else None)
        case "split":
            from .data import make_splits

            make_splits()
        case "run":
            from .run import run

            run(a.engine, a.pass_, a.limit)
        case "lat":
            from .run import lat

            lat(a.engine)
        case "probe":
            from .run import probe

            probe(a.engine, a.n)
        case "agg":
            from .agg import main as agg

            agg()
        case "tex":
            from .tex import main as tex

            tex()
        case "fig":
            from .fig import main as fig

            fig()


if __name__ == "__main__":
    main()
