"""Genera config.yml con el esquema exacto del repositorio."""
from __future__ import annotations
from collections import OrderedDict
from datetime import datetime, timezone
import yaml
from .artifacts import AssetRecord
from .consolidate import select_best_timeframe


def default_config() -> OrderedDict:
    return OrderedDict([
        ("meta", OrderedDict([
            ("version", "1.0"), ("generated_at", datetime.now(timezone.utc).isoformat()),
            ("source", "scanner_assistant_v2"), ("days", 365),
            ("exchange", "auto"), ("quick", False), ("lab_min_trades", 30),
        ])),
        ("global", OrderedDict([
            ("warmup_bars", 300), ("max_positions", 5), ("top_k_per_day", 5),
            ("ranking_method", "score_ascending"), ("risk_per_trade", 0.01),
            ("min_pf_oos", 1.2), ("require_mtf", False), ("require_profit_lock", False),
        ])),
        ("modes", OrderedDict([
            ("manual", OrderedDict([("selection", "all_signals"), ("top_k", None), ("explainability", True)])),
            ("automatic", OrderedDict([("selection", "top_k_per_day"), ("top_k", 5), ("max_positions", 5)])),
        ])),
        ("assets", OrderedDict()),
    ])


def asset_from_record(rec: AssetRecord) -> OrderedDict:
    p = rec.params or {}
    return OrderedDict([
        ("enabled", bool(rec.approved)), ("timeframe", rec.timeframe), ("htf", rec.htf),
        ("threshold", rec.threshold), ("direction", rec.direction),
        ("tp", OrderedDict([("type", p.get("tp_mode", "rr")), ("value", p.get("tp_value", 0.0))])),
        ("sl", OrderedDict([("type", p.get("sl_mode", "atr")), ("value", p.get("sl_value", 0.0))])),
        ("profit_lock", OrderedDict([
            ("enabled", float(p.get("be_trigger_pct", 0)) > 0),
            ("trigger_pct", p.get("be_trigger_pct", 0.0)),
            ("offset_pct", p.get("be_offset_pct", 0.0)),
        ])),
        ("trailing", OrderedDict([
            ("enabled", p.get("trail_mode", "none") != "none"),
            ("mode", p.get("trail_mode", "none")),
            ("activation_pct", p.get("trail_activation_pct", 0.0)),
            ("dist_atr", p.get("trail_dist_atr", 0.0)),
        ])),
        ("mtf_filter", OrderedDict([
            ("enabled", bool((rec.mtf or {}).get("enabled", False))),
            ("mode", (rec.mtf or {}).get("mode", "none")),
        ])),
        ("validation", OrderedDict(rec.validation)),
    ])


def build_config(records: list[AssetRecord]) -> OrderedDict:
    config = default_config()
    if records:
        meta = records[0].config_meta or {}
        for k in ("days", "exchange", "quick", "lab_min_trades"):
            if k in meta:
                config["meta"][k] = meta[k]
    for symbol, rec in select_best_timeframe(records).items():
        config["assets"][symbol] = asset_from_record(rec)
    return config


def dump_yaml(config: dict | OrderedDict) -> str:
    return yaml.safe_dump(config, sort_keys=False, default_flow_style=False, allow_unicode=True)
