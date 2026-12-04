"""Command line: python -m shadowmark {run,serve,scale}."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(prog="shadowmark")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="simulate, fit, calibrate, benchmark; write reports/benchmark.json")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--out", default="reports")
    s = sub.add_parser("serve", help="run the pipeline then serve the UI + API")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    sc = sub.add_parser("scale", help="fit-time scaling benchmark (1x, 3x, 10x issuers)")
    sc.add_argument("--max-mult", type=int, default=10)
    args = ap.parse_args()

    if args.cmd in (None, "run"):
        from .market.simulator import SimConfig
        from .pipeline import run, save_report

        seed = getattr(args, "seed", 7)
        out = Path(getattr(args, "out", "reports"))
        out.mkdir(parents=True, exist_ok=True)
        st = run(SimConfig(seed=seed))
        save_report(st.report, str(out / "benchmark.json"))
        print(f"report written to {out / 'benchmark.json'}")
    elif args.cmd == "serve":
        import uvicorn

        os.environ["SHADOWMARK_SEED"] = str(args.seed)
        from .api import server

        server.build_state()
        print(f"\n  ShadowMark UI ready at http://localhost:{args.port}\n")
        uvicorn.run(server.app, host=args.host, port=args.port, log_level="warning")
    elif args.cmd == "scale":
        from .engine.model import ShadowMark
        from .market.simulator import SimConfig, simulate

        print(f"{'issuers':>8} {'bonds':>7} {'prints':>8} {'ingest s':>9} {'fit s':>7} {'fit ms/bond':>12}")
        for mult in (1, 3, args.max_mult):
            md = simulate(SimConfig(seed=7, n_issuers=80 * mult))
            t = time.perf_counter()
            sm = ShadowMark(md)
            ti = time.perf_counter() - t
            t = time.perf_counter()
            sm.fit(md.valuation_day)
            tf = time.perf_counter() - t
            print(f"{80 * mult:>8} {len(md.bonds):>7} {len(md.trades['day']):>8} {ti:>9.2f} {tf:>7.2f} {1e3 * tf / len(md.bonds):>12.2f}")


if __name__ == "__main__":
    main()
