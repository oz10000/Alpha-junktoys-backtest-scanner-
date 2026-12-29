#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_scanner.py — CLI del sistema (lab / scan / dashboard)."""
from __future__ import annotations

import os
import sys
import json
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def cmd_lab(args):
    from scanner_lab import run_full_lab
    run_full_lab(
        symbols=args.symbols.split(",") if args.symbols else None,
        days=args.days,
        timeframes=args.timeframes.split(",") if args.timeframes else None,
        exchange=args.exchange,
        quick=args.quick,
        config_out=args.config_out,
        output_dir=args.output_dir,
        min_trades=args.min_trades,
    )


def cmd_scan(args):
    from scanner_engine import load_config, scan_market
    cfg = load_config(args.config)
    out = scan_market(cfg, mode=args.mode, top_k=args.top_k,
                      lookback=args.lookback)
    print(f"\n=== SCAN [{out['mode']}] {out['generated_at']} ===")
    print(f"Señales: {out['n_signals']}")
    if out.get("skipped_unapproved"):
        print(f"Omitidos (no aprobados): {out['skipped_unapproved']}")
    for s in out["signals"]:
        print(f"  {s['symbol']:<12} {s['direction']:<6} "
              f"score={s['score']:<6} conf={s['confidence']:<5} "
              f"entry={s['entry']} tp={s['tp']} sl={s['sl']}")
    if out["errors"]:
        print("Errores:")
        for e in out["errors"]:
            print(f"  {e['symbol']}: {e['error']}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"Señales escritas en {args.json}")
    return 0


def cmd_dashboard(_args):
    script = os.path.join(ROOT, "streamlit_scanner.py")
    if not os.path.exists(script):
        print("No existe streamlit_scanner.py")
        return 1
    return subprocess.call(["streamlit", "run", script])


def main():
    p = argparse.ArgumentParser(prog="run_scanner.py")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("lab", help="Ejecutar laboratorio de descubrimiento")
    pl.add_argument("--symbols", default=None)
    pl.add_argument("--days", type=int, default=None)
    pl.add_argument("--timeframes", default=None)
    pl.add_argument("--exchange", default=None)
    pl.add_argument("--quick", action="store_true")
    pl.add_argument("--min-trades", type=int, default=None)
    pl.add_argument("--config-out", default=None)
    pl.add_argument("--output-dir", default=None)
    pl.set_defaults(func=cmd_lab)

    ps = sub.add_parser("scan", help="Ejecutar escáner sobre mercado actual")
    ps.add_argument("--config", default=os.path.join(ROOT, "scanner_config.yaml"))
    ps.add_argument("--mode", choices=["manual", "automatic"], default="manual")
    ps.add_argument("--top-k", type=int, default=None)
    ps.add_argument("--lookback", type=int, default=2)
    ps.add_argument("--json", default=None)
    ps.set_defaults(func=cmd_scan)

    pd = sub.add_parser("dashboard", help="Lanzar Streamlit")
    pd.set_defaults(func=cmd_dashboard)

    args = p.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
