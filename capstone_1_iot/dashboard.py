"""Capstone 1 (IoT Fleet): Generate a self-contained industrial health dashboard from live diagnostics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path

try:
    from .tools import compute_mosfet_power_loss, rank_maintenance_priority, read_telemetry
except ImportError:
    from tools import compute_mosfet_power_loss, rank_maintenance_priority, read_telemetry


def build_diagnostic_payload(workdir: Path, telemetry_rel: str = "data/fleet_telemetry.json") -> dict:
    """Run real telemetry validation, priority ranking, and MOSFET loss tools to gather live data."""
    tel = read_telemetry(workdir, telemetry_rel)
    if not tel.get("ok"):
        raise RuntimeError(f"Cannot build dashboard: {tel.get('error')} - {tel.get('detail')}")

    records = tel["records"]
    quarantined = tel["quarantined"]
    ranking = rank_maintenance_priority(workdir, records)
    if not ranking.get("ok"):
        raise RuntimeError(f"Ranking failed: {ranking.get('error')} - {ranking.get('detail')}")

    notes_by_id = {r["node_id"]: r.get("notes", "") for r in records if isinstance(r, dict)}
    enriched_motors = []
    for item in ranking["ranked"]:
        loss_res = None
        if item.get("id_a") is not None:
            loss_res = compute_mosfet_power_loss(
                workdir,
                id_a=item["id_a"],
                rds_ohm=0.044,
                ta_c=item["temp_c"],
                r_theta_ja=12.5,
            )
        enriched_motors.append({
            **item,
            "notes": notes_by_id.get(item["node_id"], ""),
            "power_loss_w": loss_res["power_loss_w"] if loss_res and loss_res.get("ok") else None,
            "tj_est_c": loss_res["tj_est_c"] if loss_res and loss_res.get("ok") else None,
            "thermal_status": loss_res["thermal_status"] if loss_res and loss_res.get("ok") else None,
        })

    summary = ranking["summary"]
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "telemetry_file": telemetry_rel,
        "total_monitored": ranking["total_analyzed"],
        "healthy_count": summary["NOMINAL"],
        "warning_count": summary["WARNING"],
        "critical_count": summary["CRITICAL"],
        "faulty_count": len(ranking["faulty_nodes"]),
        "quarantined_count": len(quarantined),
        "motors": enriched_motors,
        "quarantined": quarantined,
    }


def _render_motor_rows(motors: list[dict]) -> str:
    rows = []
    for m in motors:
        prio = html.escape(m["priority"])
        prio_cls = prio.lower()
        node_id = html.escape(m["node_id"])
        notes = html.escape(m.get("notes") or "")
        bus_cls = "bad" if m["bus_v"] < 18.0 else "ok"
        vds_cls = "bad" if m["vds_peak_v"] > 100.0 else "ok"
        tmp_cls = "bad" if m["temp_c"] > 85.0 else "ok"
        ploss = f"{m['power_loss_w']:.2f} W" if m["power_loss_w"] is not None else "—"
        tj = f"{m['tj_est_c']:.1f} &deg;C" if m["tj_est_c"] is not None else "—"
        faults_html = (
            " ".join(f'<span class="tag">{html.escape(f)}</span>' for f in m["faults"])
            if m["faults"]
            else '<span class="tag tag-ok">healthy</span>'
        )
        rows.append(
            f'<tr data-priority="{prio}" data-node="{node_id.lower()}">'
            f'<td><span class="badge badge-{prio_cls}">{prio}</span></td>'
            f'<td><strong>{node_id}</strong><div class="sub">{notes}</div></td>'
            f'<td class="num {bus_cls}">{m["bus_v"]:.1f} V</td>'
            f'<td class="num {vds_cls}">{m["vds_peak_v"]:.1f} V</td>'
            f'<td class="num {tmp_cls}">{m["temp_c"]:.1f} &deg;C</td>'
            f'<td class="num">{ploss}<div class="sub">T<sub>j</sub>: {tj}</div></td>'
            f'<td>{faults_html}<div class="explain">{html.escape(m["explanation"])}</div></td>'
            f'<td class="rec">{html.escape(m["recommendation"])}</td>'
            f'</tr>'
        )
    return "\n".join(rows)


def _render_quarantine_rows(quarantined: list[dict]) -> str:
    if not quarantined:
        return '<tr><td colspan="3" class="sub">No corrupted records detected.</td></tr>'
    return "\n".join(
        f"<tr><td>{q.get('index', '?')}</td>"
        f"<td><code>{html.escape(str(q.get('node_id', 'missing')))}</code></td>"
        f"<td><span class=\"tag\">{html.escape(str(q.get('reason', 'unknown')))}</span></td></tr>"
        for q in quarantined
    )


def generate_dashboard(
    workdir: Path | None = None,
    telemetry_rel: str = "data/fleet_telemetry.json",
    output_rel: str = "out/dashboard.html",
) -> Path:
    """Build and write the self-contained industrial HTML dashboard from live diagnostic results."""
    workdir = workdir or Path(__file__).resolve().parent
    data = build_diagnostic_payload(workdir, telemetry_rel=telemetry_rel)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Industrial Motor Health &amp; Fault Diagnostic Dashboard</title>
<style>
  :root {{
    --bg: #0b101b; --panel: #131b2e; --border: #23304d; --text: #e6edf7; --muted: #93a4c3;
    --crit: #ef4444; --warn: #f59e0b; --ok: #10b981; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 28px 20px 48px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px; }}
  h1 {{ margin: 0; font-size: 1.65rem; letter-spacing: 0.2px; }}
  .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
  .meta {{ font-size: 0.85rem; color: var(--muted); text-align: right; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.6px; }}
  .kpi-val {{ font-size: 2rem; font-weight: 700; margin-top: 6px; }}
  .kpi-crit {{ border-left: 4px solid var(--crit); }} .kpi-crit .kpi-val {{ color: var(--crit); }}
  .kpi-warn {{ border-left: 4px solid var(--warn); }} .kpi-warn .kpi-val {{ color: var(--warn); }}
  .kpi-ok {{ border-left: 4px solid var(--ok); }} .kpi-ok .kpi-val {{ color: var(--ok); }}
  .kpi-info {{ border-left: 4px solid var(--accent); }} .kpi-info .kpi-val {{ color: var(--accent); }}
  .toolbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  button.fbtn {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 14px; cursor: pointer; font-weight: 600; font-size: 0.85rem; }}
  button.fbtn.active {{ background: var(--accent); color: #06121e; border-color: var(--accent); }}
  input.search {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 12px; min-width: 220px; font-size: 0.9rem; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; margin-bottom: 24px; }}
  .card-title {{ padding: 14px 18px; border-bottom: 1px solid var(--border); font-weight: 700; font-size: 1rem; display: flex; justify-content: space-between; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 12px 14px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ background: #0f1626; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.5px; }}
  td.num, th.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  td.bad {{ color: #fca5a5; font-weight: 700; }}
  td.ok {{ color: #a7f3d0; }}
  .sub {{ color: var(--muted); font-size: 0.78rem; margin-top: 2px; }}
  .explain {{ color: #cbd5e1; font-size: 0.82rem; margin-top: 6px; }}
  .rec {{ color: #e2e8f0; font-size: 0.83rem; min-width: 240px; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.4px; }}
  .badge-critical {{ background: rgba(239,68,68,.18); color: #f87171; border: 1px solid rgba(239,68,68,.45); }}
  .badge-warning {{ background: rgba(245,158,11,.18); color: #fbbf24; border: 1px solid rgba(245,158,11,.45); }}
  .badge-nominal {{ background: rgba(16,185,129,.18); color: #34d399; border: 1px solid rgba(16,185,129,.45); }}
  .tag {{ display: inline-block; background: #1e293b; border: 1px solid #334155; color: #f8fafc; border-radius: 4px; padding: 2px 7px; font-size: 0.75rem; margin: 0 4px 4px 0; }}
  .tag-ok {{ background: rgba(16,185,129,.12); border-color: rgba(16,185,129,.35); color: #6ee7b7; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Intelligent Industrial Motor Health &amp; Diagnostic System</h1>
      <div class="subtitle">IRF540N MOSFET Telemetry, Fault Triage &amp; Maintenance Priority Console</div>
    </div>
    <div class="meta">
      <div>Source: <code>{html.escape(data['telemetry_file'])}</code></div>
      <div>Generated: {html.escape(data['generated_at'])}</div>
    </div>
  </header>

  <section class="kpis">
    <div class="kpi kpi-info"><div class="kpi-label">Total Motors Monitored</div><div class="kpi-val">{data['total_monitored']}</div></div>
    <div class="kpi kpi-ok"><div class="kpi-label">Healthy Motors</div><div class="kpi-val">{data['healthy_count']}</div></div>
    <div class="kpi kpi-warn"><div class="kpi-label">Faulty Motors</div><div class="kpi-val">{data['faulty_count']}</div></div>
    <div class="kpi kpi-crit"><div class="kpi-label">Critical Alerts</div><div class="kpi-val">{data['critical_count']}</div></div>
  </section>

  <div class="toolbar">
    <div class="filters">
      <button class="fbtn active" onclick="filterPriority('ALL', this)">All ({data['total_monitored']})</button>
      <button class="fbtn" onclick="filterPriority('CRITICAL', this)">CRITICAL ({data['critical_count']})</button>
      <button class="fbtn" onclick="filterPriority('WARNING', this)">WARNING ({data['warning_count']})</button>
      <button class="fbtn" onclick="filterPriority('NOMINAL', this)">NOMINAL ({data['healthy_count']})</button>
    </div>
    <input class="search" type="search" placeholder="Search motor ID..." oninput="searchNodes(this.value)">
  </div>

  <div class="card">
    <div class="card-title"><span>Motor Fleet Telemetry &amp; Maintenance Triage</span><span>Limits: Vds &le; 100 V | Temp &le; 85 &deg;C | Bus &ge; 18 V</span></div>
    <div class="table-wrap">
      <table id="motor-table">
        <thead>
          <tr>
            <th>Priority</th>
            <th>Motor Node</th>
            <th class="num">Bus Voltage</th>
            <th class="num">Vds Peak</th>
            <th class="num">Temp</th>
            <th class="num">MOSFET Loss / T<sub>j</sub></th>
            <th>Faults &amp; Diagnosis</th>
            <th>Maintenance Recommendation</th>
          </tr>
        </thead>
        <tbody>
          {_render_motor_rows(data['motors'])}
        </tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-title"><span>Quarantined Corrupted Telemetry</span><span>{data['quarantined_count']} quarantined row(s)</span></div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Row Index</th><th>Node ID</th><th>Quarantine Reason</th></tr></thead>
        <tbody>
          {_render_quarantine_rows(data['quarantined'])}
        </tbody>
      </table>
    </div>
  </div>
</div>

<script>
  let activePriority = 'ALL';
  let activeSearch = '';
  function applyFilters() {{
    document.querySelectorAll('#motor-table tbody tr').forEach(tr => {{
      const pMatch = activePriority === 'ALL' || tr.dataset.priority === activePriority;
      const nMatch = !activeSearch || tr.dataset.node.includes(activeSearch);
      tr.style.display = (pMatch && nMatch) ? '' : 'none';
    }});
  }}
  function filterPriority(prio, btn) {{
    activePriority = prio;
    document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    applyFilters();
  }}
  function searchNodes(val) {{
    activeSearch = val.trim().toLowerCase();
    applyFilters();
  }}
</script>
</body>
</html>
"""
    out_path = workdir / output_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate industrial motor health HTML dashboard.")
    ap.add_argument("--telemetry", default="data/fleet_telemetry.json")
    ap.add_argument("--output", default="out/dashboard.html")
    args = ap.parse_args()
    path = generate_dashboard(telemetry_rel=args.telemetry, output_rel=args.output)
    print(f"Generated industrial dashboard at {path}")
