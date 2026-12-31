"""Parseo de artifacts del Scan Lab."""
from __future__ import annotations

import csv, io, json, zipfile
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
import yaml
from .github_client import RunArtifact


@dataclass
class AssetRecord:
    symbol: str; timeframe: str; htf: Optional[str]
    threshold: float; direction: str
    params: dict[str, Any]; mtf: dict[str, Any]
    approved: bool; validation: dict[str, Any]
    metrics: dict[str, Any]; labs: dict[str, Any]; wfo: dict[str, Any]
    config_meta: dict[str, Any]
    run_id: int; run_number: int; workflow_name: str
    created_at: datetime; artifact_name: str; artifact_id: int

    @property
    def exp_oos(self) -> Optional[float]:
        v = self.validation.get("exp_oos")
        return float(v) if v is not None else None

    @property
    def pf_oos(self) -> Optional[float]:
        v = self.validation.get("pf_oos")
        return float(v) if v is not None else None

    @property
    def pbo(self) -> Optional[float]:
        v = self.validation.get("pbo")
        return float(v) if v is not None else None

    @property
    def wfo_consistency(self) -> Optional[str]:
        return self.validation.get("wfo_consistency")


def _find_member(zf: zipfile.ZipFile, basename: str) -> Optional[str]:
    for name in zf.namelist():
        if name.split("/")[-1] == basename:
            return name
    return None


def parse_artifact_zip(zip_bytes: bytes, run_artifact: RunArtifact) -> list[AssetRecord]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        config_name = _find_member(zf, "scanner_config.yaml")
        report_name = _find_member(zf, "research_report.json")
        if not report_name:
            raise ValueError(f"{run_artifact.artifact_name} sin research_report.json")
        config = yaml.safe_load(zf.read(config_name)) if config_name else {}
        report = json.loads(zf.read(report_name))

    config_meta = config.get("meta", {}) or {}
    records = []
    for asset in report.get("assets", []):
        symbol = asset["symbol"]
        config_asset = (config.get("assets") or {}).get(symbol, {})
        validation = asset.get("validation") or config_asset.get("validation") or {}
        approved = bool(asset.get("approved", validation.get("approved", False)))
        records.append(AssetRecord(
            symbol=symbol, timeframe=asset.get("timeframe", ""),
            htf=asset.get("htf"), threshold=float(asset.get("threshold", 0.0)),
            direction=asset.get("direction", "SHORT"),
            params=asset.get("params", {}) or {}, mtf=asset.get("mtf", {}) or {},
            approved=approved, validation=validation,
            metrics=asset.get("metrics", {}) or {},
            labs=asset.get("labs", {}) or {}, wfo=asset.get("wfo", {}) or {},
            config_meta=config_meta,
            run_id=run_artifact.run_id, run_number=run_artifact.run_number,
            workflow_name=run_artifact.workflow_name,
            created_at=run_artifact.created_at,
            artifact_name=run_artifact.artifact_name,
            artifact_id=run_artifact.artifact_id,
        ))
    return records
