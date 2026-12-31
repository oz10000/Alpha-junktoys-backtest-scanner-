"""
Cliente GitHub Actions:
- Listar runs y artifacts del workflow Scanner Lab.
- Descargar artifacts.
- Actualizar scanner_config.yaml en el repositorio (commit vía API Contents).
- Lanzar workflow_dispatch del workflow Scanner Run.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timezone
from typing import Iterable, Optional

import requests

API = "https://api.github.com"


@dataclass
class RunArtifact:
    run_id: int
    run_number: int
    workflow_name: str
    created_at: datetime
    artifact_id: int
    artifact_name: str
    size_in_bytes: int


def parse_github_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class GitHubClient:
    def __init__(self, token: str, owner: str, repo: str):
        self.token = token
        self.owner = owner
        self.repo = repo
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "scanner-assistant-v2/1.0",
        })

    def _get(self, path: str, params: Optional[dict] = None, timeout: int = 60):
        r = self.session.get(f"{API}{path}", params=params, timeout=timeout)
        r.raise_for_status()
        return r

    def _put(self, path: str, json_body: dict, timeout: int = 60):
        r = self.session.put(f"{API}{path}", json=json_body, timeout=timeout)
        r.raise_for_status()
        return r

    def _post(self, path: str, json_body: dict, timeout: int = 60):
        r = self.session.post(f"{API}{path}", json=json_body, timeout=timeout)
        r.raise_for_status()
        return r

    # ── Runs y artifacts ──────────────────────────────────────────
    def list_workflow_runs(
        self, workflow_file: str,
        created_from: Optional[datetime] = None,
        created_to: Optional[datetime] = None,
        time_from: Optional[dt_time] = None,
        time_to: Optional[dt_time] = None,
        run_number_min: Optional[int] = None,
        run_number_max: Optional[int] = None,
        per_page: int = 100,
    ) -> Iterable[dict]:
        params = {"per_page": per_page}
        path = f"/repos/{self.owner}/{self.repo}/actions/workflows/{workflow_file}/runs"
        page = 1
        while True:
            params["page"] = page
            data = self._get(path, params).json()
            runs = data.get("workflow_runs", [])
            if not runs:
                break
            for run in runs:
                created = parse_github_datetime(run["created_at"])
                if created_from and created < created_from:
                    continue
                if created_to and created > created_to:
                    continue
                if time_from and created.time() < time_from:
                    continue
                if time_to and created.time() > time_to:
                    continue
                if run_number_min is not None and run.get("run_number", 0) < run_number_min:
                    continue
                if run_number_max is not None and run.get("run_number", 0) > run_number_max:
                    continue
                yield run
            if len(runs) < per_page:
                break
            page += 1

    def list_artifacts_for_run(self, run_id: int) -> list[dict]:
        path = f"/repos/{self.owner}/{self.repo}/actions/runs/{run_id}/artifacts"
        return self._get(path, {"per_page": 100}).json().get("artifacts", [])

    def iter_artifacts(self, workflow_file: str, artifact_name_contains: Optional[str] = None, **filters) -> Iterable[RunArtifact]:
        for run in self.list_workflow_runs(workflow_file, **filters):
            created = parse_github_datetime(run["created_at"])
            for art in self.list_artifacts_for_run(run["id"]):
                if art.get("expired"):
                    continue
                if artifact_name_contains and artifact_name_contains.lower() not in art["name"].lower():
                    continue
                yield RunArtifact(
                    run_id=run["id"], run_number=run.get("run_number", run["id"]),
                    workflow_name=run.get("name") or workflow_file,
                    created_at=created, artifact_id=art["id"],
                    artifact_name=art["name"], size_in_bytes=art.get("size_in_bytes", 0),
                )

    def download_artifact(self, artifact_id: int) -> bytes:
        path = f"/repos/{self.owner}/{self.repo}/actions/artifacts/{artifact_id}/zip"
        return self.session.get(f"{API}{path}", timeout=300).content

    # ── Actualizar config.yml en el repo ──────────────────────────
    def update_repo_file(self, path: str, content: str, message: str, branch: str = "main") -> dict:
        """
        Crea o actualiza un archivo en el repositorio mediante la API Contents.
        Requiere un PAT classic con scope 'repo'.
        """
        url = f"/repos/{self.owner}/{self.repo}/contents/{path}"
        # Obtener SHA si existe
        sha = None
        try:
            r = self._get(url, {"ref": branch})
            sha = r.json().get("sha")
        except requests.HTTPError:
            pass
        body = {
            "message": message,
            "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
            "branch": branch,
        }
        if sha:
            body["sha"] = sha
        r = self._put(url, body)
        return r.json()

    # ── Lanzar workflow_dispatch ──────────────────────────────────
    def dispatch_workflow(self, workflow_file: str, ref: str = "main", inputs: Optional[dict] = None) -> None:
        """
        Lanza un workflow_dispatch. Requiere PAT classic con scope 'workflow'
        además de 'repo'.
        """
        path = f"/repos/{self.owner}/{self.repo}/actions/workflows/{workflow_file}/dispatches"
        body = {"ref": ref}
        if inputs:
            body["inputs"] = inputs
        self._post(path, body)
