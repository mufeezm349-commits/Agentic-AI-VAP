"""Capstone 1 (IoT Fleet): Sandboxed tools for telemetry ingestion, validation, diagnostics, and reporting."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb

REQUIRED_TELEMETRY_KEYS = ("bus_v", "vds_peak_v", "temp_c")


def _resolve_safe_path(workdir: Path, rel_path: str, *, allow_workdir: bool = False) -> Path:
    """Resolve a path inside workdir, blocking directory traversal and external paths."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Path must be a non-empty string.")
    base = workdir.resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        raise PermissionError(f"Path '{rel_path}' escapes workspace.")
    if not allow_workdir and target == base:
        raise PermissionError("Path cannot target workspace root directly.")
    return target


def _is_valid_number(value: object) -> bool:
    """Return True only for finite int/float values (excluding booleans, NaN, and Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        target = _resolve_safe_path(workdir, directory, allow_workdir=True)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_telemetry(workdir: Path, filepath: str) -> dict:
    try:
        target = _resolve_safe_path(workdir, filepath, allow_workdir=False)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON list of telemetry records."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict):
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            node_id = row.get("node_id")
            if not isinstance(node_id, str) or not node_id.strip():
                quarantined.append({"index": idx, "reason": "missing_node_id"})
                continue
            if any(k not in row for k in REQUIRED_TELEMETRY_KEYS):
                quarantined.append({"index": idx, "node_id": node_id, "reason": "missing_telemetry_fields"})
                continue
            vals = [row[k] for k in REQUIRED_TELEMETRY_KEYS]
            if "id_a" in row:
                vals.append(row["id_a"])
            if any(not _is_valid_number(v) for v in vals):
                quarantined.append({"index": idx, "node_id": node_id, "reason": "NaN_Inf_or_non_numeric"})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_specs(workdir: Path, query_text: str) -> dict:
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": False, "error": "ValueError", "detail": "query_text must be a non-empty string."}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("iot_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(2, col.count()), include=["documents", "distances"])
        return {"ok": True, "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])]}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        target = _resolve_safe_path(workdir, filepath, allow_workdir=False)
        if target.exists() and target.is_dir():
            return {"ok": False, "error": "IsADirectoryError", "detail": f"'{filepath}' is a directory."}
        if not isinstance(content, str):
            return {"ok": False, "error": "ValueError", "detail": "content must be a string."}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def compute_mosfet_power_loss(
    workdir: Path,
    id_a: float,
    rds_ohm: float = 0.044,
    ta_c: float = 25.0,
    r_theta_ja: float = 62.0,
) -> dict:
    """
    C-S-F-V Custom Tool 1: Calculate MOSFET ohmic power loss and junction temperature.

    Context: Evaluates IRF540N conduction heating (P = Id^2 * Rds(on)) and thermal rise.
    Specification: Computes power_loss_w and tj_est_c = ta_c + (power_loss_w * r_theta_ja).
    Failure Modes: Rejects booleans, NaN, Inf, and negative physical inputs with ValueError.
    Verification: Covered by unit tests for normal math, thermal flags, and invalid inputs.
    """
    try:
        params = {
            "id_a": id_a,
            "rds_ohm": rds_ohm,
            "ta_c": ta_c,
            "r_theta_ja": r_theta_ja,
        }
        for name, val in params.items():
            if not _is_valid_number(val):
                return {"ok": False, "error": "ValueError", "detail": f"Parameter '{name}' must be a finite number."}

        id_val = float(id_a)
        rds_val = float(rds_ohm)
        ta_val = float(ta_c)
        rth_val = float(r_theta_ja)

        if id_val < 0 or rds_val < 0 or rth_val < 0 or ta_val < -273.15:
            return {
                "ok": False,
                "error": "ValueError",
                "detail": "Negative current/resistance/thermal-resistance or sub-absolute-zero ambient temp is invalid.",
            }

        p_loss = (id_val ** 2) * rds_val
        tj_est = ta_val + (p_loss * rth_val)

        if tj_est > 175.0:
            thermal_status = "CRITICAL"
        elif tj_est > 85.0:
            thermal_status = "WARNING"
        else:
            thermal_status = "NOMINAL"

        return {
            "ok": True,
            "power_loss_w": round(p_loss, 4),
            "tj_est_c": round(tj_est, 2),
            "thermal_status": thermal_status,
            "within_max_tj": tj_est <= 175.0,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _diagnose_record(row: dict) -> dict:
    """Evaluate fault conditions, explanation, recommendation, and deterministic severity score."""
    node_id = row["node_id"]
    bus_v = float(row["bus_v"])
    vds_peak_v = float(row["vds_peak_v"])
    temp_c = float(row["temp_c"])

    faults: list[str] = []
    explanations: list[str] = []
    recommendations: list[str] = []
    score = 0.0

    if vds_peak_v > 100.0:
        faults.append("inductive_ringing")
        overshoot = vds_peak_v - 100.0
        score += 35.0 + min(overshoot, 40.0)
        explanations.append(f"Vds peak {vds_peak_v:.1f} V exceeds 100 V MOSFET limit (inductive ringing).")
        recommendations.append("Inspect TVS clamp diode, RC snubber network, and gate resistor.")

    if temp_c > 85.0:
        faults.append("thermal_runaway")
        overshoot = temp_c - 85.0
        score += 35.0 + min(overshoot, 40.0)
        explanations.append(f"Temperature {temp_c:.1f} C exceeds 85 C enclosure limit (thermal runaway risk).")
        recommendations.append("Check cooling fan airflow, heatsink mounting/paste, and phase current.")

    if bus_v < 18.0:
        faults.append("transient_brownout")
        undershoot = 18.0 - bus_v
        score += 25.0 + min(undershoot * 2.0, 30.0)
        explanations.append(f"Bus voltage {bus_v:.1f} V is below 18 V rail threshold (transient brownout).")
        recommendations.append("Verify 24 V PSU stability, wiring terminals, and bulk decoupling capacitors.")

    if not faults:
        priority = "NOMINAL"
        explanation = "All telemetry parameters within IRF540N and enclosure operating limits."
        recommendation = "Continue routine telemetry monitoring."
    elif len(faults) >= 2 or vds_peak_v > 105.0 or temp_c > 90.0 or bus_v < 15.0:
        priority = "CRITICAL"
        explanation = " ".join(explanations)
        recommendation = "IMMEDIATE SHUTDOWN & INSPECTION: " + " ".join(recommendations)
    else:
        priority = "WARNING"
        explanation = " ".join(explanations)
        recommendation = "SCHEDULE MAINTENANCE: " + " ".join(recommendations)

    return {
        "node_id": node_id,
        "priority": priority,
        "severity_score": round(score, 2),
        "bus_v": bus_v,
        "vds_peak_v": vds_peak_v,
        "temp_c": temp_c,
        "id_a": float(row["id_a"]) if "id_a" in row and _is_valid_number(row["id_a"]) else None,
        "faults": faults,
        "explanation": explanation,
        "recommendation": recommendation,
    }


def rank_maintenance_priority(workdir: Path, records: list[dict]) -> dict:
    """
    C-S-F-V Custom Tool 2: Classify motor nodes into CRITICAL / WARNING / NOMINAL priority.

    Context: Triages industrial motor health from validated telemetry logs.
    Specification: Scores Vds > 100 V, temp > 85 C, and bus < 18 V; sorts highest severity first.
    Failure Modes: Rejects non-list input with SchemaError and skips malformed records safely.
    Verification: Covered by unit tests for priority classification, sorting, and bad record handling.
    """
    try:
        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "records must be a JSON list of motor dicts."}

        ranked: list[dict] = []
        skipped: list[dict] = []
        for idx, row in enumerate(records):
            if not isinstance(row, dict) or not isinstance(row.get("node_id"), str) or not row["node_id"].strip():
                skipped.append({"index": idx, "reason": "missing_or_invalid_node_id"})
                continue
            if any(k not in row or not _is_valid_number(row[k]) for k in REQUIRED_TELEMETRY_KEYS):
                skipped.append({"index": idx, "node_id": row["node_id"], "reason": "invalid_telemetry_values"})
                continue
            ranked.append(_diagnose_record(row))

        priority_order = {"CRITICAL": 0, "WARNING": 1, "NOMINAL": 2}
        ranked.sort(key=lambda r: (priority_order[r["priority"]], -r["severity_score"], r["node_id"]))

        summary = {
            "CRITICAL": sum(1 for r in ranked if r["priority"] == "CRITICAL"),
            "WARNING": sum(1 for r in ranked if r["priority"] == "WARNING"),
            "NOMINAL": sum(1 for r in ranked if r["priority"] == "NOMINAL"),
        }
        faulty_nodes = [r["node_id"] for r in ranked if r["faults"]]

        return {
            "ok": True,
            "total_analyzed": len(ranked),
            "summary": summary,
            "faulty_nodes": faulty_nodes,
            "ranked": ranked,
            "skipped": skipped,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_telemetry": read_telemetry,
    "query_specs": query_specs,
    "write_report": write_report,
    "compute_mosfet_power_loss": compute_mosfet_power_loss,
    "rank_maintenance_priority": rank_maintenance_priority,
}
