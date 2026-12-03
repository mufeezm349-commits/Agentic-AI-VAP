"""Capstone 1 (IoT Fleet): ReAct loop that finds and reports hardware faults."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

try:
    from .ingest import ingest_domain_kb
    from .memory import EpisodicMemory
    from .tools import TOOL_REGISTRY
except ImportError:
    from ingest import ingest_domain_kb
    from memory import EpisodicMemory
    from tools import TOOL_REGISTRY

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def _llm_decide(goal: str, trace: list[dict], precedents: list[dict]) -> dict:
    load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_replace_with_your_real_key":
        raise RuntimeError("Missing GROQ_API_KEY; use --mock-llm offline.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY a single raw JSON object starting with '{' and ending with '}'. "
                    "Never write text outside JSON. "
                    'Schema: {"thought": "...", "tool": "list_dir|read_telemetry|query_specs|rank_maintenance_priority|compute_mosfet_power_loss|write_report|FINAL_ANSWER", "args": {...}}. '
                    "Tools: list_dir(directory), read_telemetry(filepath), query_specs(query_text), "
                    "rank_maintenance_priority(records), compute_mosfet_power_loss(id_a, rds_ohm, ta_c, r_theta_ja), "
                    "write_report(filepath, content), FINAL_ANSWER(). "
                    "Use relative workspace paths (e.g. 'data', 'out/iot_report.md'), call rank_maintenance_priority and compute_mosfet_power_loss before write_report, "
                    "and list all faulty node_ids with explanations and maintenance actions."
                ),
            },
            {"role": "user", "content": json.dumps({"goal": goal, "precedents": precedents, "trace": trace[-5:]})},
        ],
        "temperature": 0.1,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"
    resp = None
    for attempt in range(4):
        req_body = dict(payload)
        if attempt >= 1 and resp is not None and resp.status_code == 400:
            req_body["messages"] = payload["messages"] + [
                {"role": "user", "content": "Return ONLY a valid JSON object starting with '{'. No prose."}
            ]
            req_body["max_tokens"] = 700
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=req_body,
            timeout=30,
        )
        if resp.status_code not in (400, 429) or attempt == 3:
            break
        wait_s = min(float(resp.headers.get("Retry-After", 4 * (attempt + 1))), 25.0) if resp.status_code == 429 else 1.0
        time.sleep(wait_s)
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"].strip()
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1] if start != -1 and end > start else raw)


def _build_diagnostic_report(
    records: list[dict],
    quarantined: list[dict],
    ranking_obs: dict,
    loss_obs: dict,
    top_node_id: str,
) -> str:
    """Format a structured industrial motor health and maintenance Markdown report."""
    summary = ranking_obs.get("summary", {})
    faulty_nodes = ranking_obs.get("faulty_nodes", [])
    ranked = ranking_obs.get("ranked", [])

    lines = [
        "# IoT Fleet Fault Diagnosis & Maintenance Report",
        "",
        "## Fleet Overview",
        f"- **Total Motors Monitored (Valid)**: {len(records)}",
        f"- **Healthy Motors (NOMINAL)**: {summary.get('NOMINAL', 0)}",
        f"- **Warning Alerts (WARNING)**: {summary.get('WARNING', 0)}",
        f"- **Critical Alerts (CRITICAL)**: {summary.get('CRITICAL', 0)}",
        f"- **Faulty Motors Detected**: {len(faulty_nodes)}",
        f"- **Quarantined Corrupt Rows**: {len(quarantined)}",
        f"- **Fault Nodes Detected**: {', '.join(faulty_nodes) if faulty_nodes else 'None'}",
        "",
        "## MOSFET Power Loss & Junction Temperature Estimate",
        f"- **Evaluated Highest-Priority Motor**: `{top_node_id}`",
        f"- **Estimated Ohmic Power Loss (P_loss)**: {loss_obs.get('power_loss_w', 'N/A')} W",
        f"- **Estimated Junction Temperature (T_j)**: {loss_obs.get('tj_est_c', 'N/A')} °C ({loss_obs.get('thermal_status', 'N/A')})",
        "",
        "## Maintenance Priority & Fault Breakdown",
        "",
        "| Priority | Node ID | Bus (V) | Vds Peak (V) | Temp (°C) | Faults | Explanation & Recommended Action |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for item in ranked:
        faults_str = ", ".join(item["faults"]) if item["faults"] else "none"
        detail = f"{item['explanation']} **Action:** {item['recommendation']}"
        lines.append(
            f"| {item['priority']} | {item['node_id']} | {item['bus_v']:.1f} | {item['vds_peak_v']:.1f} | "
            f"{item['temp_c']:.1f} | {faults_str} | {detail} |"
        )

    if quarantined:
        lines.extend([
            "",
            "## Quarantined Telemetry Records",
            "",
            "| Index | Node ID | Quarantine Reason |",
            "| ---: | --- | --- |",
        ])
        for q in quarantined:
            lines.append(f"| {q.get('index', '?')} | {q.get('node_id', 'missing')} | {q.get('reason', 'unknown')} |")

    return "\n".join(lines) + "\n"


def _mock_decide(step: int, trace: list[dict], precedents: list[dict], telemetry_rel: str) -> dict:
    warm = any("fleet_telemetry" in p["lesson"] or "data/" in p["lesson"] for p in precedents)
    last_obs = trace[-1]["observation"] if trace else {}

    if warm and step == 1:
        return {"thought": "Recalled AAR precedent: read data telemetry directly.", "tool": "read_telemetry", "args": {"filepath": telemetry_rel}}
    if not warm:
        if step == 1:
            return {"thought": "Try default telemetry filename.", "tool": "read_telemetry", "args": {"filepath": "missing_fleet.json"}}
        if step == 2 and not last_obs.get("ok"):
            return {"thought": "Recover from FileNotFoundError by listing data/.", "tool": "list_dir", "args": {"directory": "data"}}
        if step == 3:
            entries = [e for e in last_obs.get("entries", []) if e.endswith(".json")]
            target = telemetry_rel if (telemetry_rel != "data/fleet_telemetry.json") else f"data/{entries[0]}" if entries else telemetry_rel
            return {"thought": f"Inspect discovered file {target}.", "tool": "read_telemetry", "args": {"filepath": target}}

    telemetry_step = next((r["observation"] for r in reversed(trace) if r["tool"] == "read_telemetry" and r["observation"].get("ok")), {})
    records = telemetry_step.get("records", [])
    quarantined = telemetry_step.get("quarantined", [])

    if not any(r["tool"] == "query_specs" for r in trace):
        return {
            "thought": "Check IRF540N Vds, TVS clamp, and thermal derating limits from Chroma specs.",
            "tool": "query_specs",
            "args": {"query_text": "MOSFET max Vds, enclosure temperature, and R_theta_JA thermal derating"},
        }

    ranking_step = next((r["observation"] for r in reversed(trace) if r["tool"] == "rank_maintenance_priority" and r["observation"].get("ok")), None)
    if ranking_step is None:
        return {
            "thought": "Rank all valid motors into CRITICAL, WARNING, and NOMINAL maintenance priorities.",
            "tool": "rank_maintenance_priority",
            "args": {"records": records},
        }

    loss_step = next((r["observation"] for r in reversed(trace) if r["tool"] == "compute_mosfet_power_loss" and r["observation"].get("ok")), None)
    ranked = ranking_step.get("ranked", [])
    top_node = ranked[0] if ranked else {}
    top_node_id = top_node.get("node_id", "N/A")
    if loss_step is None:
        id_a = top_node.get("id_a") if top_node.get("id_a") is not None else 10.0
        ta_c = top_node.get("temp_c", 25.0)
        return {
            "thought": f"Compute MOSFET ohmic power loss and junction temperature for highest-priority node {top_node_id}.",
            "tool": "compute_mosfet_power_loss",
            "args": {"id_a": id_a, "rds_ohm": 0.044, "ta_c": ta_c, "r_theta_ja": 12.5},
        }

    report = _build_diagnostic_report(records, quarantined, ranking_step, loss_step, top_node_id)
    return {
        "thought": "Generate final IoT diagnostic Markdown report with ranked faults and recommendations.",
        "tool": "write_report",
        "args": {"filepath": "out/iot_report.md", "content": report},
    }


def run_agent(
    goal: str,
    workdir: Path | None = None,
    db_dir: Path | None = None,
    telemetry_rel: str = "data/fleet_telemetry.json",
    max_steps: int = 10,
    mock_llm: bool = False,
) -> dict:
    workdir = workdir or Path(__file__).resolve().parent
    db_dir = db_dir or (workdir / "capstone_memory")
    ingest_domain_kb(workdir / "data", db_dir)
    mem = EpisodicMemory(db_dir)
    precedents = mem.recall(goal)

    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        decision = _mock_decide(step, trace, precedents, telemetry_rel) if mock_llm else _llm_decide(goal, trace, precedents)
        tool = decision.get("tool", "UNKNOWN")
        args = decision.get("args", {})
        if tool == "FINAL_ANSWER":
            break
        fn = TOOL_REGISTRY.get(tool)
        if fn is None:
            obs = {"ok": False, "error": "UnknownTool", "detail": f"Unregistered tool '{tool}'."}
        elif not isinstance(args, dict):
            obs = {"ok": False, "error": "InvalidArgs", "detail": "Tool args must be a JSON object."}
        else:
            try:
                obs = fn(workdir, **args)
            except Exception as exc:
                obs = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        status = "ok" if obs.get("ok") else "error"
        if status == "ok" and any(e["status"] == "error" for e in trace):
            status = "recovered"
        trace.append({
            "step": step,
            "thought": decision.get("thought", ""),
            "tool": tool,
            "args": args,
            "status": status,
            "observation": obs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        if tool == "write_report" and obs.get("ok"):
            break

    trace_path = workdir / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in trace) + "\n", encoding="utf-8")
    lesson = f"Inspect '{telemetry_rel}' directly in data/ before checking IRF540N thermal/Vds thresholds."
    mem.store_aar(goal, lesson, len(trace))
    return {"goal": goal, "steps": len(trace), "recalled": len(precedents), "trace_path": str(trace_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Diagnose IoT fleet overvoltage and thermal anomalies.")
    ap.add_argument("--telemetry", default="data/fleet_telemetry.json")
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_agent(args.goal, telemetry_rel=args.telemetry, mock_llm=args.mock_llm), indent=2))
