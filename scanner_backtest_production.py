#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_backtest_production.py — 基于已批准 scanner 配置的长周期回测。

用法:
  python scanner_backtest_production.py --years 1 --capital 1000 --lev-mode all
  python scanner_backtest_production.py --years 2 --capital 10000 --lev-mode all

输出 (results/backtest_production/<run_id>/):
  trades.csv                    逐笔交易（含杠杆、强平、MFE/MAE、退出原因）
  equity_100.csv               100 USD 初始资金曲线
  equity_1000.csv              1000 USD
  equity_10000.csv             10000 USD
  summary.json                 全部汇总指标
  leverage_analysis.csv        各杠杆档位 PF/WR/Exp/强平次数/最终资金
  hourly_stats.csv             PF、trades、PnL per hour
  daily_stats.csv              PF、trades、PnL per day
  wait_analysis.csv            信号“等待机会成本”分析
  asset_ranking.csv            每个批准资产的独立指标
  leverage_optimal.json        最优杠杆的数值结论
"""
from __future__ import annotations

import os
import sys
import json
import math
import argparse
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

# ── 导入仓库现有模块（必须与 scanner 同源）────────────────────────────
from WagnerJunkToys4 import (
    fetch_recent, compute_dog_score, resample_tf, _interval_minutes,
)
from scanner_lab import build_indicator_frame, _htf_arrays
from scanner_engine import load_config


# ══════════════════════════════════════════════════════════════════════════
# 1. 配置读取：只保留 approved 的资产
# ══════════════════════════════════════════════════════════════════════════
def load_approved_assets(cfg_path="scanner_config.yaml"):
    cfg = load_config(cfg_path)
    assets = cfg.get("assets", {}) or {}
    approved = {}
    for sym, a in assets.items():
        val = a.get("validation") or {}
        if a.get("enabled") and val.get("approved") is True:
            approved[sym] = a
    return cfg.get("global", {}) or {}, approved


# ══════════════════════════════════════════════════════════════════════════
# 2. 信号生成（与 scanner_engine 完全同逻辑，但遍历全历史）
# ══════════════════════════════════════════════════════════════════════════
def generate_historical_signals(df, score, atr_arr, asset_cfg, global_cfg):
    """
    返回 signals: np.array[bool]，与 df 等长。
    严格复刻 scanner_engine._generate_signals_from 的过滤条件：
      · score < threshold
      · MTF 过滤（若 enabled）
    """
    threshold = float(asset_cfg.get("threshold", 20.0))
    warmup = int(global_cfg.get("warmup_bars", 300))

    sig = np.asarray(score, dtype=float) < threshold

    # ── MTF 过滤 ──────────────────────────────────────────────────────
    mtf_cfg = asset_cfg.get("mtf_filter", {}) or {}
    htf = asset_cfg.get("htf")
    if mtf_cfg.get("enabled") and htf:
        df_h = resample_tf(df, htf)
        if df_h is not None and len(df_h) >= 50:
            ctx = _htf_arrays(df, df_h, threshold, _interval_minutes(htf))
            mode = mtf_cfg.get("mode", "none")
            valid = ctx["valid"]
            if mode == "score":
                sig &= valid & (ctx["score"] < threshold)
            elif mode == "trend":
                sig &= valid & (ctx["trend"] == -1)
            elif mode == "score+trend":
                sig &= valid & (ctx["score"] < threshold) & (ctx["trend"] == -1)
            elif mode == "score+trend+adx":
                sig &= valid & (ctx["score"] < threshold) & \
                       (ctx["trend"] == -1) & (ctx["adx"] > 20)

    # warmup 前不允许信号
    sig[:warmup] = False
    return sig


# ══════════════════════════════════════════════════════════════════════════
# 3. 杠杆与强平
# ══════════════════════════════════════════════════════════════════════════
def liquidation_price(entry, sl_price, leverage, side="short",
                      mmr=0.004, buffer=0.001):
    """
    简化的孤立保证金强平价。
    side="short": 价格上涨导致强平。
    公式近似：强平损失 ≈ 1/L - mmr - buffer。
    返回强平价格；若杠杆低到不会被强平，返回 None。
    """
    loss_threshold = 1.0 / leverage - mmr - buffer
    if loss_threshold <= 0:
        return None  # 理论上不会强平
    if side == "short":
        return entry * (1.0 + loss_threshold)
    else:
        return entry * (1.0 - loss_threshold)


def simulate_with_leverage(trades, leverage, mmr=0.004, buffer=0.001):
    """
    对已经模拟好的 trades（net 是**无杠杆**的回报率，按保证金计）
    应用杠杆，返回新 trades 列表，新增字段：
      lev_net       杠杆后的保证金回报率
      liquidated    是否被强平
      liq_price     强平价
    """
    out = []
    for t in trades:
        entry = t["entry"]
        side = t.get("direction", "SHORT").lower()
        liq = liquidation_price(entry, t["sl_price"], leverage,
                                side=side, mmr=mmr, buffer=buffer)
        # 判断是否在持仓期间触及强平价
        liquidated = False
        if liq is not None:
            # 简化：用 MFE/MAE 判断是否触及强平
            if side == "short" and t.get("mfe", 0) is not None:
                # 最高价相对 entry 的涨幅
                high_move = (t["entry"] + t["mfe"]) / t["entry"] - 1
                if entry * (1 + high_move) >= liq:
                    liquidated = True
            elif side == "long" and t.get("mae", 0) is not None:
                low_move = (t["entry"] - t["mae"]) / t["entry"] - 1
                if entry * (1 + low_move) <= liq:
                    liquidated = True

        if liquidated:
            lev_net = -1.0  # 保证金全部损失
        else:
            lev_net = t["net"] * leverage

        out.append({
            **t,
            "leverage": leverage,
            "lev_net": lev_net,
            "liquidated": liquidated,
            "liq_price": liq,
        })
    return out


# ══════════════════════════════════════════════════════════════════════════
# 4. 核心回测（单资产）
# ══════════════════════════════════════════════════════════════════════════
def backtest_asset(sym, asset_cfg, global_cfg, days):
    """
    返回该资产的 trades 列表。
    与 scanner_engine 使用同一套 TP/SL/BE/trailing 逻辑。
    """
    from scanner_lab import simulate_trade_flex  # 复用仓库模拟器

    tf = asset_cfg.get("timeframe", "5m")
    warmup = int(global_cfg.get("warmup_bars", 300))
    df = fetch_recent(sym, days, interval=tf,
                      exchange=global_cfg.get("exchange", "auto"))
    if df is None or len(df) < warmup + 50:
        return []

    score, atr_arr, _ = compute_dog_score(df)
    score = np.asarray(score, dtype=float)
    atr_arr = np.asarray(atr_arr, dtype=float)

    signals = generate_historical_signals(df, score, atr_arr, asset_cfg, global_cfg)

    # 从 asset_cfg 提取参数
    sl_cfg = asset_cfg.get("sl", {}) or {}
    tp_cfg = asset_cfg.get("tp", {}) or {}
    pl_cfg = asset_cfg.get("profit_lock", {}) or {}
    tr_cfg = asset_cfg.get("trailing", {}) or {}

    sl_mode = "atr" if sl_cfg.get("type") == "atr" else "pct"
    sl_value = float(sl_cfg.get("value", 2.0))
    tp_mode = "rr" if tp_cfg.get("type") == "rr" else "pct"
    tp_value = float(tp_cfg.get("value", 1.5))
    be_trigger = float(pl_cfg.get("trigger_pct", 0.0)) if pl_cfg.get("enabled") else 0.0
    be_offset = float(pl_cfg.get("offset_pct", 0.0)) if pl_cfg.get("enabled") else 0.0
    trail_mode = tr_cfg.get("mode", "none") if tr_cfg.get("enabled") else "none"
    trail_act = float(tr_cfg.get("activation_pct", 0.0)) if tr_cfg.get("enabled") else 0.0
    trail_dist = float(tr_cfg.get("dist_atr", 0.0)) if tr_cfg.get("enabled") else 0.0

    # 成本：使用仓库的 legacy_commission（如果 costs_v2 没启用）
    from WagnerJunkToys4 import _legacy_commission
    commission_frac = _legacy_commission(global_cfg) or 0.0

    trades = simulate_trade_flex(
        df["high"].values.astype(float),
        df["low"].values.astype(float),
        df["close"].values.astype(float),
        atr_arr,
        signals,
        score,
        sl_mode=sl_mode, sl_value=sl_value,
        tp_mode=tp_mode, tp_value=tp_value,
        be_trigger_pct=be_trigger, be_offset_pct=be_offset,
        trail_mode=trail_mode, trail_activation_pct=trail_act,
        trail_dist_atr=trail_dist,
        commission_frac=commission_frac,
        max_bars=int(global_cfg.get("max_bars", 200)),
        cfg_costs_v2=global_cfg.get("costs_v2"),
        direction=asset_cfg.get("direction", "SHORT"),
        interval_minutes=_interval_minutes(tf),
    )

    # 补充时间戳和 symbol
    for t in trades:
        t["symbol"] = sym
        t["tf"] = tf
        t["entry_ts"] = str(df["timestamp"].iloc[t["entry_bar"]])
        t["exit_ts"] = str(df["timestamp"].iloc[min(t["exit_bar"], len(df) - 1)])

    return trades


# ══════════════════════════════════════════════════════════════════════════
# 5. 统计指标
# ══════════════════════════════════════════════════════════════════════════
def compute_stats(trades, initial_capital=1000.0, lev_key="lev_net"):
    """基于 trades 列表和 lev_key 计算汇总指标。"""
    if not trades:
        return {}
    nets = np.array([t[lev_key] for t in trades], dtype=float)
    wins = nets[nets > 0]
    losses = nets[nets < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    wr = 100.0 * len(wins) / len(nets) if len(nets) else 0.0
    exp_bps = float(nets.mean() * 10000) if len(nets) else 0.0

    # equity
    eq = initial_capital * (1 + nets).cumprod()
    final = float(eq[-1]) if len(eq) else initial_capital
    ret_pct = (final / initial_capital - 1) * 100.0

    # drawdown
    peak = np.maximum.accumulate(eq)
    dd = float(abs((eq / peak - 1).min() * 100.0)) if len(eq) else 0.0

    # 时间
    ts = pd.to_datetime([t["entry_ts"] for t in trades])
    span_days = max((ts.max() - ts.min()).total_seconds() / 86400.0, 1e-6)

    return {
        "N": len(nets),
        "WR": round(wr, 2),
        "PF": round(pf, 3) if np.isfinite(pf) else ("inf" if pf > 0 else 0.0),
        "Exp_bps": round(exp_bps, 3),
        "Final_capital": round(final, 2),
        "Return_pct": round(ret_pct, 2),
        "DD_pct": round(dd, 2),
        "Trades_per_day": round(len(nets) / span_days, 3),
        "PnL_per_day_pct": round(ret_pct / span_days, 4) if span_days > 0 else 0.0,
    }


# ══════════════════════════════════════════════════════════════════════════
# 6. 时间维度统计
# ══════════════════════════════════════════════════════════════════════════
def time_stats(trades, lev_key="lev_net"):
    """按小时、按天聚合。"""
    if not trades:
        return pd.DataFrame(), pd.DataFrame()

    rows = []
    for t in trades:
        ts = pd.to_datetime(t["entry_ts"])
        rows.append({
            "hour": ts.hour,
            "day": ts.day_name(),
            "lev_net": t[lev_key],
        })
    df = pd.DataFrame(rows)

    def _agg(g):
        nets = g["lev_net"].values
        gp = nets[nets > 0].sum()
        gl = -nets[nets < 0].sum()
        pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
        return pd.Series({
            "N": len(nets),
            "PF": round(pf, 3) if np.isfinite(pf) else "inf",
            "WR": round(100.0 * (nets > 0).mean(), 2),
            "Exp_bps": round(nets.mean() * 10000, 3),
            "PnL_sum_pct": round(nets.sum() * 100, 3),
        })

    hourly = df.groupby("hour").apply(_agg).reset_index()
    daily = df.groupby("day").apply(_agg).reset_index()
    return hourly, daily


# ══════════════════════════════════════════════════════════════════════════
# 7. 等待机会成本分析
# ══════════════════════════════════════════════════════════════════════════
def wait_analysis(trades, all_trades_by_symbol):
    """
    对每笔已执行的交易，检查同一时刻是否有一个“更好的”信号被忽略。
    简化：用同一天的交易比较 score。score 越低（越负）越强。
    返回 DataFrame，包含 opportunity_cost 和 wait_was_better。
    """
    rows = []
    for t in trades:
        sym = t["symbol"]
        ts = pd.to_datetime(t["entry_ts"])
        day = ts.date()
        # 同一 symbol 同一天的其他交易
        siblings = [x for x in all_trades_by_symbol.get(sym, [])
                    if pd.to_datetime(x["entry_ts"]).date() == day
                    and x["entry_bar"] != t["entry_bar"]]
        if not siblings:
            rows.append({
                "symbol": sym, "entry_ts": t["entry_ts"],
                "score": t.get("score_entry"),
                "best_sibling_score": None,
                "opportunity_cost_score": 0.0,
                "wait_was_better": False,
            })
            continue

        best = min(siblings, key=lambda x: x.get("score_entry", 999))
        score_now = t.get("score_entry", 999)
        score_best = best.get("score_entry", 999)
        opp = max(0.0, score_now - score_best)  # 分数越低越好，所以差值为正表示错过了更好的
        rows.append({
            "symbol": sym, "entry_ts": t["entry_ts"],
            "score": score_now,
            "best_sibling_score": score_best,
            "opportunity_cost_score": round(opp, 3),
            "wait_was_better": opp > 5.0,  # 阈值可调
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════
# 8. 主流程
# ══════════════════════════════════════════════════════════════════════════
def run(years=1, capital=1000, lev_mode="all", out_dir=None):
    days = int(years * 365)
    global_cfg, approved = load_approved_assets()
    if not approved:
        print("[!] No hay activos approved=true en scanner_config.yaml")
        return

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = out_dir or os.path.join(
        "results", "backtest_production", f"{run_id}_{years}y_{capital}usd")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[i] Backtest production: {len(approved)} activos, {days} días, "
          f"capital={capital}, lev_mode={lev_mode}")

    # ── 1. 单资产回测（无杠杆）───────────────────────────────────────
    all_trades = []
    by_symbol = defaultdict(list)
    for sym, acfg in approved.items():
        print(f"  → {sym} ({acfg.get('timeframe')})...")
        trades = backtest_asset(sym, acfg, global_cfg, days)
        all_trades.extend(trades)
        by_symbol[sym].extend(trades)
        print(f"     {len(trades)} trades")

    if not all_trades:
        print("[!] Sin trades.")
        return

    # ── 2. 杠杆分析 ──────────────────────────────────────────────────
    lev_values = [1, 2, 3, 5, 10] if lev_mode == "all" else \
                 [float(x) for x in lev_mode.split(",")]
    lev_rows = []
    for lev in lev_values:
        lev_trades = simulate_with_leverage(all_trades, lev)
        stats = compute_stats(lev_trades, initial_capital=capital, lev_key="lev_net")
        liq_count = sum(1 for t in lev_trades if t["liquidated"])
        lev_rows.append({
            "leverage": lev,
            "N": stats["N"],
            "PF": stats["PF"],
            "WR": stats["WR"],
            "Exp_bps": stats["Exp_bps"],
            "Return_pct": stats["Return_pct"],
            "Final_capital": stats["Final_capital"],
            "DD_pct": stats["DD_pct"],
            "Liquidations": liq_count,
        })
    lev_df = pd.DataFrame(lev_rows).sort_values("leverage")
    lev_df.to_csv(os.path.join(out_dir, "leverage_analysis.csv"), index=False)

    # 选最优杠杆：在无强平的前提下 Return_pct 最高
    valid = lev_df[lev_df["Liquidations"] == 0]
    if valid.empty:
        valid = lev_df
    optimal = valid.loc[valid["Return_pct"].idxmax()].to_dict() if not valid.empty else {}
    with open(os.path.join(out_dir, "leverage_optimal.json"), "w") as f:
        json.dump(optimal, f, indent=2, default=str)

    # ── 3. 用最优杠杆生成逐笔交易和资金曲线 ──────────────────────────
    opt_lev = float(optimal.get("leverage", 1.0))
    final_trades = simulate_with_leverage(all_trades, opt_lev)

    # trades.csv
    pd.DataFrame(final_trades).to_csv(
        os.path.join(out_dir, "trades.csv"), index=False)

    # equity for 100 / 1000 / 10000
    for cap in (100, 1000, 10000):
        eq = [cap]
        for t in final_trades:
            eq.append(eq[-1] * (1 + t["lev_net"]))
        pd.DataFrame({"equity": eq}).to_csv(
            os.path.join(out_dir, f"equity_{cap}.csv"), index=False)

    # ── 4. 汇总 ──────────────────────────────────────────────────────
    summary = {
        "run_id": run_id,
        "years": years,
        "days": days,
        "capital": capital,
        "leverage_optimal": opt_lev,
        "n_assets_approved": len(approved),
        "n_trades": len(final_trades),
        "global": compute_stats(final_trades, initial_capital=capital),
        "leverage_table": lev_rows,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # ── 5. 时间维度 ──────────────────────────────────────────────────
    hourly, daily = time_stats(final_trades)
    hourly.to_csv(os.path.join(out_dir, "hourly_stats.csv"), index=False)
    daily.to_csv(os.path.join(out_dir, "daily_stats.csv"), index=False)

    # ── 6. 等待分析 ──────────────────────────────────────────────────
    wait_df = wait_analysis(final_trades, by_symbol)
    wait_df.to_csv(os.path.join(out_dir, "wait_analysis.csv"), index=False)

    # ── 7. 资产排名 ──────────────────────────────────────────────────
    asset_rows = []
    for sym, ts in by_symbol.items():
        lev_ts = simulate_with_leverage(ts, opt_lev)
        s = compute_stats(lev_ts, initial_capital=capital)
        asset_rows.append({"symbol": sym, **s})
    pd.DataFrame(asset_rows).sort_values("PF", ascending=False).to_csv(
        os.path.join(out_dir, "asset_ranking.csv"), index=False)

    print(f"[✓] Output: {out_dir}")
    print(f"    Trades: {len(final_trades)} · PF: {summary['global']['PF']} · "
          f"Return: {summary['global']['Return_pct']}% · DD: {summary['global']['DD_pct']}%")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--years", type=int, default=1, choices=[1, 2])
    p.add_argument("--capital", type=float, default=1000.0)
    p.add_argument("--lev-mode", default="all",
                   help="'all' o csv: '1,2,3,5,10'")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()
    run(years=args.years, capital=args.capital,
        lev_mode=args.lev_mode, out_dir=args.out_dir)
