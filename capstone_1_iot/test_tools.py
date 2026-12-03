"""Capstone 1 (IoT Fleet): Test missing file recovery, quarantine, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_1_iot.agent import run_agent
from capstone_1_iot.dashboard import generate_dashboard
from capstone_1_iot.ingest import ingest_domain_kb
from capstone_1_iot.tools import (
    TOOL_REGISTRY,
    compute_mosfet_power_loss,
    list_dir,
    rank_maintenance_priority,
    read_telemetry,
    write_report,
)


def test_iot_tools_handle_missing_and_corrupt(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "bad.json").write_text('[{"node_id": "N1", "bus_v": "NaN", "vds_peak_v": 50, "temp_c": 40}]', encoding="utf-8")
    miss = read_telemetry(tmp_path, "nope.json")
    assert miss["ok"] is False and miss["hints"] == ["data/bad.json"]

    res = read_telemetry(tmp_path, "data/bad.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1 and len(res["records"]) == 0
    assert list_dir(tmp_path, "data")["ok"] is True


def test_iot_agent_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Diagnose IoT fleet overvoltage and thermal anomalies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "iot_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]


def test_quarantine_nan_inf_missing_id_and_malformed(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    payload = (
        '['
        '{"node_id": "N-OK", "bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": 45.0},'
        '{"node_id": "N-STR-NAN", "bus_v": "NaN", "vds_peak_v": 50.0, "temp_c": 45.0},'
        '{"node_id": "N-BARE-NAN", "bus_v": NaN, "vds_peak_v": 50.0, "temp_c": 45.0},'
        '{"node_id": "N-INF", "bus_v": 24.0, "vds_peak_v": Infinity, "temp_c": 45.0},'
        '{"node_id": "N-NINF", "bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": -Infinity},'
        '{"bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": 45.0},'
        '{"node_id": "", "bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": 45.0},'
        '{"node_id": "N-BOOL", "bus_v": true, "vds_peak_v": 50.0, "temp_c": 45.0},'
        '{"node_id": "N-MISSING-FIELD", "bus_v": 24.0, "vds_peak_v": 50.0},'
        '"malformed-string-row"'
        ']'
    )
    (data_dir / "mixed.json").write_text(payload, encoding="utf-8")

    res = read_telemetry(tmp_path, "data/mixed.json")
    assert res["ok"] is True
    assert [r["node_id"] for r in res["records"]] == ["N-OK"]
    assert len(res["quarantined"]) == 9


def test_hardening_invalid_json_wrong_root_and_traversal(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "broken.json").write_text("{bad json", encoding="utf-8")
    (data_dir / "wrong_root.json").write_text('{"node_id": "N1"}', encoding="utf-8")

    bad_json = read_telemetry(tmp_path, "data/broken.json")
    assert bad_json["ok"] is False and bad_json["error"] == "JSONDecodeError"

    wrong_root = read_telemetry(tmp_path, "data/wrong_root.json")
    assert wrong_root["ok"] is False and wrong_root["error"] == "SchemaError"

    assert list_dir(tmp_path, "../../")["error"] == "PermissionError"
    assert read_telemetry(tmp_path, "../../etc/passwd")["error"] == "PermissionError"
    assert write_report(tmp_path, "../../evil.md", "nope")["error"] == "PermissionError"
    assert write_report(tmp_path, ".", "nope")["error"] == "PermissionError"


def test_compute_mosfet_power_loss_csfv(tmp_path: Path):
    nom = compute_mosfet_power_loss(tmp_path, id_a=5.0, rds_ohm=0.044, ta_c=25.0, r_theta_ja=12.5)
    assert nom["ok"] is True
    assert nom["power_loss_w"] == 1.1
    assert nom["tj_est_c"] == 38.75
    assert nom["thermal_status"] == "NOMINAL"
    assert nom["within_max_tj"] is True

    crit = compute_mosfet_power_loss(tmp_path, id_a=15.0, rds_ohm=0.044, ta_c=70.0, r_theta_ja=12.5)
    assert crit["ok"] is True
    assert crit["power_loss_w"] == 9.9
    assert crit["tj_est_c"] == 193.75
    assert crit["thermal_status"] == "CRITICAL"
    assert crit["within_max_tj"] is False

    for bad_kwargs in (
        {"id_a": -2.0, "rds_ohm": 0.044, "ta_c": 25.0, "r_theta_ja": 12.5},
        {"id_a": 5.0, "rds_ohm": -0.01, "ta_c": 25.0, "r_theta_ja": 12.5},
        {"id_a": float("nan"), "rds_ohm": 0.044, "ta_c": 25.0, "r_theta_ja": 12.5},
        {"id_a": 5.0, "rds_ohm": float("inf"), "ta_c": 25.0, "r_theta_ja": 12.5},
        {"id_a": True, "rds_ohm": 0.044, "ta_c": 25.0, "r_theta_ja": 12.5},
    ):
        err = compute_mosfet_power_loss(tmp_path, **bad_kwargs)
        assert err["ok"] is False and err["error"] == "ValueError"


def test_rank_maintenance_priority_and_fault_thresholds(tmp_path: Path):
    records = [
        {"node_id": "M-OK", "bus_v": 24.0, "vds_peak_v": 55.0, "temp_c": 48.0},
        {"node_id": "M-RING-WARN", "bus_v": 24.0, "vds_peak_v": 103.0, "temp_c": 60.0},
        {"node_id": "M-TEMP-CRIT", "bus_v": 24.0, "vds_peak_v": 60.0, "temp_c": 95.0},
        {"node_id": "M-BROWNOUT-CRIT", "bus_v": 12.0, "vds_peak_v": 35.0, "temp_c": 50.0},
        {"node_id": "M-BAD", "bus_v": float("nan"), "vds_peak_v": 40.0, "temp_c": 40.0},
    ]
    res = rank_maintenance_priority(tmp_path, records)
    assert res["ok"] is True
    assert res["total_analyzed"] == 4
    assert len(res["skipped"]) == 1
    assert res["summary"] == {"CRITICAL": 2, "WARNING": 1, "NOMINAL": 1}
    assert set(res["faulty_nodes"]) == {"M-TEMP-CRIT", "M-BROWNOUT-CRIT", "M-RING-WARN"}
    assert res["ranked"][0]["priority"] == "CRITICAL"
    assert res["ranked"][-1]["node_id"] == "M-OK"
    assert res["ranked"][-1]["priority"] == "NOMINAL"
    assert all(item["explanation"] and item["recommendation"] for item in res["ranked"])

    bad_type = rank_maintenance_priority(tmp_path, "not-a-list")  # type: ignore[arg-type]
    assert bad_type["ok"] is False and bad_type["error"] == "SchemaError"


def test_agent_uses_custom_tools_and_lists_all_faulty_nodes(tmp_path: Path):
    assert "compute_mosfet_power_loss" in TOOL_REGISTRY
    assert "rank_maintenance_priority" in TOOL_REGISTRY

    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    rule_count = ingest_domain_kb(tmp_path / "data", tmp_path / "capstone_memory")
    assert rule_count >= 8

    run_agent("Diagnose industrial motor fleet faults.", workdir=tmp_path, mock_llm=True)
    trace = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    tools_used = {row["tool"] for row in trace if row["status"] in ("ok", "recovered")}
    assert {"read_telemetry", "query_specs", "rank_maintenance_priority", "compute_mosfet_power_loss", "write_report"} <= tools_used

    report_text = (tmp_path / "out" / "iot_report.md").read_text(encoding="utf-8")
    for expected_fault_node in ("NODE-02", "NODE-04", "NODE-06", "NODE-07", "NODE-08", "NODE-10", "NODE-12", "NODE-13"):
        assert expected_fault_node in report_text
    assert "Quarantined Corrupt Rows**: 2" in report_text


def test_dashboard_uses_live_diagnostics(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    records = [
        {"node_id": "CUSTOM-MOTOR-A", "bus_v": 24.0, "vds_peak_v": 45.0, "temp_c": 42.0, "id_a": 5.0},
        {"node_id": "CUSTOM-MOTOR-B", "bus_v": 14.5, "vds_peak_v": 112.0, "temp_c": 93.0, "id_a": 14.0},
    ]
    (data_dir / "fleet_telemetry.json").write_text(json.dumps(records), encoding="utf-8")

    dash_path = generate_dashboard(workdir=tmp_path)
    assert dash_path.exists()
    html_text = dash_path.read_text(encoding="utf-8")
    assert "CUSTOM-MOTOR-A" in html_text
    assert "CUSTOM-MOTOR-B" in html_text
    assert "NODE-10" not in html_text
    assert "IMMEDIATE SHUTDOWN" in html_text
