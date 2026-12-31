"""Guarda y carga el estado de la sesión (registros + config) en JSON."""
from __future__ import annotations
import json, os
from dataclasses import asdict
from datetime import datetime
from typing import Optional
from .artifacts import AssetRecord

STATE_DIR = "scanner_assistant_v2_state"


def _ensure():
    os.makedirs(STATE_DIR, exist_ok=True)


def save_state(records: list[AssetRecord], yaml_text: str, metadata: Optional[dict] = None) -> str:
    _ensure()
    path = os.path.join(STATE_DIR, f"state_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json")
    payload = {
        "saved_at": datetime.utcnow().isoformat(),
        "metadata": metadata or {},
        "yaml": yaml_text,
        "records": [asdict(r) for r in records],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, default=str, ensure_ascii=False)
    return path


def load_state(path: str) -> tuple[list[dict], str, dict]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get("records", []), payload.get("yaml", ""), payload.get("metadata", {})
