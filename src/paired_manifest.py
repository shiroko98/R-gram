"""Pair independently launched Base and R-gram runs on identical randomized cases."""
from __future__ import annotations

import copy
import fcntl
import json
import os
from pathlib import Path
import secrets
import uuid


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def acquire_manifest(root: Path, arm: str, template: dict) -> dict:
    """Return a fresh randomized manifest, pairing counterpart runs FIFO.

    If the opposite arm has an unpaired run, reuse its exact manifest. Otherwise
    issue a new, unique run seed and queue that manifest for the other arm.
    """
    if arm not in ("base", "rgram"):
        raise ValueError(f"Unknown evaluation arm: {arm}")

    state_dir = Path(root) / ".paired_eval"
    pending_dir = state_dir / "pending"
    pending_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"

    with (state_dir / "state.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get("version") != 1:
                raise RuntimeError("Unsupported paired-evaluation state version")
        else:
            state = {"version": 1, "issued_seeds": [], "pending": []}

        pending = state["pending"]
        match_index = next(
            (i for i, item in enumerate(pending) if item["first_arm"] != arm),
            None,
        )
        if match_index is not None:
            item = pending.pop(match_index)
            manifest_path = pending_dir / f"{item['pair_id']}.json"
            if not manifest_path.is_file():
                raise RuntimeError(
                    f"Paired manifest is missing for {item['pair_id']}; "
                    "refusing to evaluate a different sample set"
                )
            manifest = json.loads(manifest_path.read_text())
            _write_json(state_path, state)
            manifest_path.unlink()
            return manifest

        issued = set(state["issued_seeds"])
        while True:
            # The high range keeps generated case seeds disjoint from the
            # legacy fixed seeds in evaluation_manifest.json.
            run_seed = secrets.randbelow((1 << 52) - (1 << 32)) + (1 << 32)
            if run_seed not in issued:
                break

        manifest = copy.deepcopy(template)
        cases = manifest.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("Evaluation manifest has no cases")
        for index, case in enumerate(cases):
            case["seed"] = run_seed * 1000 + index

        pair_id = uuid.uuid4().hex
        manifest_path = pending_dir / f"{pair_id}.json"
        _write_json(manifest_path, manifest)
        state["issued_seeds"].append(run_seed)
        state["pending"].append(
            {"pair_id": pair_id, "seed": run_seed, "first_arm": arm}
        )
        _write_json(state_path, state)
        return manifest
