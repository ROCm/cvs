'''
Copyright 2025 Advanced Micro Devices Inc.
All rights reserved.

Profile-driven card renderers for Run Deck static HTML.
'''

from __future__ import annotations

import html
import json
import math
from typing import Any

from cvs.lib.report.formatting import fmt_num, link_or_text_html, upper_first
from cvs.lib.report.inference_payload import sweep_has_multi_shape_comparison
from cvs.lib.report.render.cell_card import CellCardConfig, CellCardRenderer
from cvs.lib.report.render.gate_matrix import GateMatrixRenderer
from cvs.lib.report.render.heatmap_hover import normalize_hover
from cvs.lib.report.render.loss_chart import SERIES_COLORS
from cvs.lib.report.render.panel_shell import (
    paged_table_html,
    render_artifact_links,
    render_results_table_html,
    results_table_parts,
)
from cvs.lib.report.rundeck.context import is_empty, resolve_bind
from cvs.lib.report.rundeck.runtime.sweep_charts import SweepChartRenderer
from cvs.lib.report.rundeck.runtime.theme import render_launch_panel_html
from cvs.lib.report.types import DEFAULT_GROUP_LABEL, DEFAULT_SESSION_LIFECYCLE_LABELS

SESSION_FALLBACK = DEFAULT_SESSION_LIFECYCLE_LABELS


def _default_status_hint_html(label):
    return (
        f"Click a cell's <strong>items</strong> to expand that node × {html.escape(label)}'s "
        "item breakdown and artifact links."
    )


def _suppressed_when_empty(card, data):
    if card.get("when_empty") != "hide":
        return False
    if is_empty(data):
        return True
    if str(card.get("type")) != "metric_charts" or not isinstance(data, dict):
        return False
    return not any(data.get(key) for key in ("metrics", "series", "heatmaps"))


def _fmt_pass_rate(rate):
    if rate is None:
        return "\u2014"
    pct = 100.0 * float(rate)
    rounded = round(pct, 1)
    if abs(rounded - round(rounded)) < 0.05:
        return f"{int(round(rounded))}%"
    return f"{rounded:.1f}%"


def _threshold_note(metric, threshold):
    if threshold is None:
        return ""
    direction = str(metric.get("direction") or "")
    sense = {"higher": "higher is better", "lower": "lower is better"}.get(direction, "")
    note = f"threshold {fmt_num(threshold)}"
    unit = str(metric.get("unit") or "")
    if unit:
        note = f"{note} {unit}"
    if sense:
        note = f"{note} · {sense}"
    return note


def graded_heat_class(value, threshold):
    """Band a percentage-of-reference value onto the four-step quality ramp.

    Used where a pass/fail split hides useful shape: the bands between the
    threshold and the reference separate a marginal link from a healthy one.
    Returns None when the value cannot be graded, so the caller falls back to
    its own handling.

    NaN is rejected rather than compared: every ``<`` against it is false, so
    it would fall past all three bands and land on the healthy colour, which
    is the most misleading answer available. The same holds for a NaN
    threshold, and for the infinities.

    The three upper bands split the threshold-to-100 span evenly, so the
    cutpoints move with the threshold rather than being fixed percentages.
    At the common threshold of 90: g1 below 90, g2 to 93.3, g3 to 96.7, g4
    above. At a threshold of 60 the same bands are 60, 73.3 and 86.7 wide.
    """
    if not math.isfinite(value) or not math.isfinite(threshold):
        return None
    span = 100.0 - threshold
    if span <= 0:
        return None
    if value < threshold:
        return "hm-g1"
    if value < threshold + span / 3.0:
        return "hm-g2"
    if value < threshold + 2.0 * span / 3.0:
        return "hm-g3"
    return "hm-g4"


def _heat_style(value, threshold, direction, lo, hi, scale=None):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "hm-na", ""
    if threshold is not None and direction in ("higher", "lower"):
        if scale == "graded" and direction == "higher":
            graded = graded_heat_class(value, threshold)
            if graded:
                return graded, ""
        ok = value >= threshold if direction == "higher" else value <= threshold
        return ("hm-pass" if ok else "hm-fail"), ""
    span = (hi - lo) or 1.0
    alpha = 0.15 + 0.6 * ((value - lo) / span)
    return "hm-scale", f"background:rgba(107,159,255,{alpha:.2f})"


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _metric_points(metric):
    points = []
    for point in metric.get("points") or []:
        if not isinstance(point, dict):
            continue
        value = _as_float(point.get("value"))
        if value is None:
            continue
        points.append((point, value))
    return points


def _ordered_nodes(points):
    nodes = []
    for point in points:
        node = str(point.get("node") or "")
        if node not in nodes:
            nodes.append(node)
    return nodes


def _shared_prefix(names):
    """Leading word every name shares ("power GPU2", "power GPU3" -> "power"), else ""."""
    if len(names) < 2:
        return ""
    words = [str(name).split(" ", 1) for name in names]
    first = words[0][0]
    if all(len(parts) == 2 and parts[0] == first for parts in words):
        return first
    return ""


def _worst_point(points, direction):
    if direction == "lower":
        return max(points, key=lambda item: item[1])
    return min(points, key=lambda item: item[1])


def _series_points(series):
    points = []
    for point in series.get("points") or []:
        if isinstance(point, dict):
            x, y = point.get("x"), _as_float(point.get("y"))
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            x, y = point[0], _as_float(point[1])
        else:
            continue
        if y is None:
            continue
        points.append((x, y))
    return points


def _columns_from_card(card, headers, rows, units=None, align=None):
    wanted = card.get("columns") if isinstance(card, dict) else None
    units = list(units or [])
    align = list(align or [])
    if not isinstance(wanted, list) or not wanted:
        return headers, rows, units, align
    index = {str(header): position for position, header in enumerate(headers)}
    keep = [index[str(name)] for name in wanted if str(name) in index]
    if not keep:
        return headers, rows, units, align
    return (
        [headers[position] for position in keep],
        [[row[position] if position < len(row) else "" for position in keep] for row in rows],
        [units[position] if position < len(units) else None for position in keep],
        [align[position] if position < len(align) else None for position in keep],
    )


def _table_dom_id(card, prefix):
    raw = str(card.get("id") or "") if isinstance(card, dict) else ""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw) or "results"
    return f"{prefix}-{safe}"


class DeckCardRenderer:
    """Profile-driven card renderers for Run Deck static HTML sections."""

    DEFAULT_MAX_LINE_CHART_SERIES = 40
    MAX_BAR_NODES = 16
    MAX_SERIES_LINES = 8

    def __init__(
        self,
        *,
        gate_renderer: GateMatrixRenderer | None = None,
        chart_renderer: SweepChartRenderer | None = None,
    ):
        self._gate = gate_renderer or GateMatrixRenderer()
        self._charts = chart_renderer or SweepChartRenderer()
        self._table_seq = 0

    def _next_table_id(self, prefix):
        self._table_seq += 1
        return f"{prefix}-{self._table_seq}"

    def render_run_card(self, payload: dict, _card: dict, data: Any) -> str:
        # A card may bind its own run-card rows (e.g. datasets.status_matrix.
        # run_card_display); fall back to the payload-level rows otherwise.
        rows = data if isinstance(data, list) else payload.get("run_card_display", [])
        hero_html = "".join(
            f"<div class='meta-item'><span class='meta-k'>{html.escape(label)}</span>"
            f"<span class='meta-v'>"
            f"{link_or_text_html(value, label) if is_link else html.escape(str(value))}"
            f"</span></div>"
            for label, value, is_link in rows
        )
        notes = payload.get("run_card_notes") or ""
        notes_html = f"<p class='notes'>{html.escape(notes)}</p>" if notes else ""
        return f"<div class='meta-grid'>{hero_html}</div>{notes_html}"

    @staticmethod
    def _cell_stage_times(payload, label):
        times = []
        for cell in payload.get("cells") or []:
            sec = (cell.get("cell_lifecycle") or {}).get(label)
            try:
                sec = float(sec)
            except (TypeError, ValueError):
                continue
            if sec <= 0:
                continue
            name = cell.get("subtitle") or cell.get("label") or cell.get("cell_id") or cell.get("policy") or label
            times.append((str(name), sec))
        return times

    @staticmethod
    def _stage_html(label, sec, pct, per_cell):
        head = (
            f"<span class='tl-lbl'>{html.escape(label.replace('_', ' '))}</span><span class='tl-val'>{sec:.1f}s</span>"
        )
        if not per_cell:
            return f"<div class='tl-seg' style='flex-grow:{pct:.2f}'>{head}</div>"
        cells = "".join(
            f"<div class='tl-cell' "
            f"style='flex-grow:{100.0 * cell_sec / sec:.2f}' title='{html.escape(f'{name}: {cell_sec:.1f}s')}'>"
            f"<span class='tl-lbl'>{html.escape(name)}</span>"
            f"<span class='tl-val'>{cell_sec:.1f}s</span></div>"
            for name, cell_sec in per_cell
        )
        return (
            f"<div class='tl-group' style='flex-grow:{pct:.2f}'>"
            f"<div class='tl-group-head'>{head}</div>"
            f"<div class='tl-group-body'>{cells}</div></div>"
        )

    def _plain_timeline(self, lifecycle, labels):
        """One segment per stage, sized against the full lifecycle sum."""
        timeline_total = sum(lifecycle.values()) or 1.0
        parts = []
        for lbl in labels:
            sec = lifecycle.get(lbl, 0.0)
            if sec <= 0:
                continue
            parts.append(self._stage_html(lbl, sec, 100.0 * sec / timeline_total, ()))
        return "".join(parts) or "<p class='muted'>No lifecycle timings recorded.</p>"

    def render_lifecycle(self, payload: dict, _card: dict, data: Any) -> str:
        lifecycle = data if isinstance(data, dict) else payload.get("lifecycle") or {}
        report = payload.get("report") or {}
        expand = tuple(report.get("expand_lifecycle_labels") or ())
        labels = report.get("session_lifecycle_labels", ()) or SESSION_FALLBACK
        if not expand:
            return self._plain_timeline(lifecycle, labels)
        # Expanded stages total their per-cell times: sweep cells run back to back, so the
        # session spends the sum, not the longest cell.
        per_cell = {lbl: self._cell_stage_times(payload, lbl) for lbl in expand}
        totals = {
            lbl: (sum(sec for _, sec in per_cell[lbl]) if per_cell.get(lbl) else lifecycle.get(lbl, 0.0))
            for lbl in labels
        }
        timeline_total = sum(totals.values()) or 1.0
        parts = []
        for lbl in labels:
            sec = totals[lbl]
            if sec <= 0:
                continue
            cells = per_cell.get(lbl) or ()
            parts.append(self._stage_html(lbl, sec, 100.0 * sec / timeline_total, cells))
        return "".join(parts) or "<p class='muted'>No lifecycle timings recorded.</p>"

    @staticmethod
    def _summary_card_html(summary):
        if summary.get("label"):
            title = str(summary["label"])
            meta = str(summary.get("meta") or "")
            unit = str(summary.get("headline_unit") or "tok/s")
        else:
            title = f"ISL={summary.get('isl', '')} \u00b7 OSL={summary.get('osl', '')}"
            sat = " \u00b7 saturated at max C" if summary.get("saturated") else ""
            meta = (
                f"Peak at C={summary.get('conc_at_max_tput')}"
                f" \u00b7 TTFT {fmt_num(summary.get('ttft_at_max_tput'))} ms{sat}"
            )
            unit = "tok/s"
        return (
            f"<article class='summary-card'><h3>{html.escape(title)}</h3>"
            f"<div class='summary-stat'>{fmt_num(summary['max_output_throughput'])} "
            f"<span class='headline-unit'>{html.escape(unit)}</span></div>"
            f"<div class='summary-meta'>{html.escape(meta)}</div></article>"
        )

    def render_sweep_analytics(self, payload: dict, _card: dict, data: Any) -> str:
        sweep = data if isinstance(data, dict) else {}
        summaries = sweep.get("sweep_summaries") or payload.get("sweep_summaries") or []
        summary_html = (
            "".join(self._summary_card_html(s) for s in summaries)
            or "<p class='muted'>No sweep summary (no throughput data).</p>"
        )

        cells = payload.get("cells") or []
        summary = payload.get("summary") or {}
        viewer_name = summary.get("viewer_html")
        viewer_banner = ""
        if sweep_has_multi_shape_comparison(cells) and viewer_name:
            viewer_banner = (
                "<div class='viewer-banner'>Cross-shape comparison (grouped bars and scaling trends) "
                f"is in the <a href='{html.escape(viewer_name)}'>interactive viewer</a>.</div>"
            )
        elif sweep_has_multi_shape_comparison(cells):
            viewer_banner = (
                "<div class='viewer-banner'>Cross-shape comparison charts are available in the "
                "interactive viewer sidecar.</div>"
            )

        chart_series = sweep.get("chart_series") or payload.get("chart_series") or {}
        chart_config = sweep.get("chart_config") or payload.get("chart_config") or []
        charts_html = self._charts.render_sweep_charts(chart_config, chart_series)
        hint = (
            "<p class='chart-sweep-hint'>Per-shape bars use a y/x grid; hover a bar for the exact value.</p>"
            if charts_html
            else ""
        )
        return f"<div class='summary-grid'>{summary_html}</div>{viewer_banner}{hint}{charts_html}"

    def render_gate_matrix(self, payload: dict, card: dict, data: Any) -> str:
        gate_matrix = data if isinstance(data, list) else payload.get("gate_matrix") or []
        tier_order = (payload.get("report") or {}).get("metric_tier_order") or ()
        return self._gate.render_table(gate_matrix, tier_order, table_id=_table_dom_id(card, "rd-gates"))

    def render_gate_heatmap(self, payload: dict, card: dict, data: Any) -> str:
        gate_matrix = data if isinstance(data, list) else payload.get("gate_matrix") or []
        tier_order = (payload.get("report") or {}).get("metric_tier_order") or ()
        heatmap = self._gate.render_heatmap(gate_matrix, tier_order, table_id=_table_dom_id(card, "rd-gate-heat"))
        return f"<div id='heatmap' class='heatmap-section'>{heatmap}</div>" if heatmap else ""

    def render_cell_cards(self, payload: dict, _card: dict, data: Any) -> str:
        cells = data if isinstance(data, list) else payload.get("cells") or []
        report = payload.get("report") or {}
        tier_order = report.get("metric_tier_order") or ()
        enforce = any(row[1] == "enforced" for row in payload.get("run_card_display", []) if row[0] == "Thresholds")
        cell_lifecycle_labels = tuple(report.get("cell_lifecycle_labels") or ("server_ready", "client_complete"))
        pytest_basename = (payload.get("provenance") or {}).get("pytest_html_href") or (
            (payload.get("provenance") or {}).get("pytest_html_basename", "")
        )
        config = CellCardConfig(
            tier_order=tuple(tier_order),
            headline_metric=report.get("headline_metric", "client.output_throughput"),
            enforce=enforce,
            cell_lifecycle_labels=cell_lifecycle_labels,
            pytest_html_basename=pytest_basename or None,
        )
        renderer = CellCardRenderer(config)
        cards = [renderer.render(c) for c in cells]
        summary = payload.get("summary") or {}
        banner = ""
        viewer_name = summary.get("viewer_html")
        if summary.get("mode") == "truncated" and viewer_name:
            banner = (
                f"<div class='viewer-banner'>Showing {len(cells)} of {summary.get('total_cells', len(cells))} "
                f"cells in this summary. <a href='{html.escape(viewer_name)}'>Open interactive viewer</a> "
                f"for filter and search across all cells.</div>"
            )
        empty_cells = "<p class='muted'>No cells.</p>"
        return f"{banner}<div class='cells'>{''.join(cards) or empty_cells}</div>"

    @staticmethod
    def render_table(_payload: dict, card: dict, data: Any) -> str:
        table = data if isinstance(data, dict) else {}
        headers, rows, units, align = _columns_from_card(
            card,
            list(table.get("headers") or []),
            list(table.get("rows") or []),
            table.get("units"),
            table.get("align"),
        )
        max_height = (card or {}).get("max_height")
        wrap_class = "results-wrap results-scroll" if max_height else "results-wrap"
        wrap_style = f"max-height:{max_height};overflow-y:auto" if max_height else ""
        # Every suite's full-results table uses the same page. The rows stay in
        # the HTML; only the ones past the first page start hidden.
        if rows:
            header_html, body = results_table_parts(headers, rows, units, align)
            return paged_table_html(
                _table_dom_id(card, "rd-table"),
                "results-table",
                header_html,
                body,
                wrap_class=wrap_class,
                wrap_style=wrap_style,
            )
        inner = render_results_table_html(headers, rows, empty_message="No results table rows.")
        style = f" style='{html.escape(wrap_style)}'" if wrap_style else ""
        return f"<div class='{wrap_class}'{style}>{inner}</div>"

    @staticmethod
    def render_status_matrix(payload, _card, data):
        dataset = data if isinstance(data, dict) else {}
        nodes = dataset.get("nodes") or []
        groups = dataset.get("groups") or []
        grid = dataset.get("grid") or {}
        if not nodes or not groups:
            return "<p class='muted'>No node results recorded.</p>"

        node_records = []
        for node in nodes:
            checks = []
            for group in groups:
                cell = (grid.get(node) or {}).get(group) or {}
                raw_status = str(cell.get("status") or "na").lower()
                st = "fail" if raw_status in ("fail", "failed", "error") else ("pass" if raw_status in ("pass", "passed", "ok") else "other")
                checks.append({
                    "name": str(group),
                    "status": st,
                    "msg": str(cell.get("items_summary") or ""),
                })
            node_records.append({"id": str(node), "checks": checks})

        matrix_rows = []
        for group in groups:
            row_cells = []
            for rec in node_records:
                match = next((c for c in rec["checks"] if c["name"] == str(group)), None)
                row_cells.append({
                    "node": rec["id"],
                    "status": match["status"] if match else "other",
                    "msg": match["msg"] if match else "",
                })
            matrix_rows.append({"name": str(group), "cells": row_cells})

        dom_id = _table_dom_id(_card, "rd-matrix")
        nodes_json = json.dumps(node_records).replace("</", "<\\/")
        matrix_json = json.dumps(matrix_rows).replace("</", "<\\/")
        return (
            f"<div class='rd-hm' id='{html.escape(dom_id)}'></div>"
            f"<script>(function(){{"
            f"var root=document.getElementById({json.dumps(dom_id)});if(!root)return;"
            f"var NODE_DATA={nodes_json};var MATRIX={matrix_json};var GROUP_SIZE=8;"
            "var nodes=NODE_DATA.map(function(n){"
            "var f=n.checks.filter(function(c){return c.status==='fail';}).length;"
            "var p=n.checks.filter(function(c){return c.status==='pass';}).length;"
            "return{id:n.id,checks:n.checks,failCount:f,passCount:p};});"
            "var nodeIndex={};nodes.forEach(function(n,i){nodeIndex[n.id]=i;});"
            "var failingNodes=nodes.filter(function(n){return n.failCount>0;});"
            "var failingTests=MATRIX.filter(function(r){return r.cells.some(function(c){return c.status==='fail';});}).length;"
            "var bg=document.createElement('div');bg.className='rd-drawer-bg';"
            "var dr=document.createElement('aside');dr.className='rd-drawer';"
            "dr.innerHTML='<div class=\"rd-drawer-head\"><div><div class=\"rd-eyebrow\">Node detail</div><h3 class=\"rd-dr-title\"></h3><div class=\"rd-dr-sub\"></div></div><button type=\"button\" class=\"rd-btn rd-dr-close\">Close \\u00d7</button></div><div class=\"rd-drawer-body\"></div><div class=\"rd-drawer-foot\"><button type=\"button\" class=\"rd-btn rd-dr-filter\">Filter Full Results \\u2193</button><button type=\"button\" class=\"rd-btn rd-dr-done\">Done</button></div>';"
            "document.body.appendChild(bg);document.body.appendChild(dr);"
            "function closeDr(){bg.classList.remove('open');dr.classList.remove('open');}"
            "bg.onclick=closeDr;dr.querySelector('.rd-dr-close').onclick=closeDr;dr.querySelector('.rd-dr-done').onclick=closeDr;"
            "function openDr(n){"
            "dr.querySelector('.rd-dr-title').textContent=n.id;"
            "dr.querySelector('.rd-dr-sub').textContent=n.failCount+' failed \\u00b7 '+n.passCount+' passed';"
            "var body=dr.querySelector('.rd-drawer-body');body.innerHTML='';"
            "n.checks.slice().sort(function(a,b){return(a.status==='fail'?0:1)-(b.status==='fail'?0:1);}).forEach(function(c){"
            "var item=document.createElement('div');item.className='rd-drawer-item';"
            "var left=document.createElement('div');var nm=document.createElement('div');nm.className='rd-mono';nm.textContent=c.name;"
            "var ms=document.createElement('div');ms.className='muted';ms.textContent=c.msg||(c.status==='pass'?'Passed':c.status==='fail'?'Failed':'N/A');"
            "left.appendChild(nm);left.appendChild(ms);"
            "var chip=document.createElement('span');chip.className='chip chip-'+(c.status==='other'?'na':c.status);chip.textContent=c.status==='other'?'n/a':c.status;"
            "item.appendChild(left);item.appendChild(chip);body.appendChild(item);});"
            "dr.querySelector('.rd-dr-filter').onclick=function(){var inp=document.querySelector('.rd-results-search');if(inp){inp.value=n.id;inp.dispatchEvent(new Event('input'));inp.scrollIntoView({behavior:'smooth',block:'center'});}closeDr();};"
            "bg.classList.add('open');dr.classList.add('open');}"
            "root.innerHTML='<div class=\"rd-hm-head\"><div class=\"rd-hm-summary\">'+(nodes.length-failingNodes.length)+' healthy \\u00b7 '+failingNodes.length+' failing nodes</div><div class=\"rd-pills\"><button type=\"button\" class=\"rd-pill active\" data-tf=\"all\">All tests ('+MATRIX.length+')</button><button type=\"button\" class=\"rd-pill\" data-tf=\"fail\">Failing tests ('+failingTests+')</button></div></div>'"
            "+'<div class=\"rd-hm-toolbar\"><input class=\"rd-input\" type=\"search\" placeholder=\"Find node, e.g. node-07\" /><div class=\"rd-pills\"><button type=\"button\" class=\"rd-pill active\" data-nv=\"all\">All nodes ('+nodes.length+')</button><button type=\"button\" class=\"rd-pill\" data-nv=\"fail\">Failing nodes ('+failingNodes.length+')</button></div></div>'"
            "+'<div class=\"rd-sn-table\"></div><p class=\"muted sm-hint\">Red = failed. Green = passed. Grey = not evaluated. Click a node group to expand, an N## header to collapse, or a node cell for details.</p>';"
            "var testFilter='all',nodeView='all',query='',openGroups={};"
            "function groupTitle(list){return list[0].id.replace(/^node-/,'N')+' \\u2013 '+list[list.length-1].id.replace(/^node-/,'N');}"
            "function render(){"
            "var list=root.querySelector('.rd-sn-table');list.innerHTML='';var q=query.trim().toLowerCase();"
            "var cols=nodes.filter(function(n){return q?n.id.toLowerCase().indexOf(q)>=0:(nodeView==='all'||n.failCount>0);});"
            "var rowsSrc=MATRIX.filter(function(r){return testFilter==='all'||r.cells.some(function(c){return c.status==='fail';});});"
            "if(!cols.length||!rowsSrc.length){list.innerHTML='<p class=\"muted\">No matching tests or nodes.</p>';return;}"
            "var gMap={},groups=[];cols.forEach(function(n){var g=Math.floor(nodeIndex[n.id]/GROUP_SIZE);if(!gMap[g]){gMap[g]={key:g,nodes:[],open:!!q||!!openGroups[g]};groups.push(gMap[g]);}gMap[g].nodes.push(n);});"
            "var units=[];groups.forEach(function(gr){if(gr.open){gr.nodes.forEach(function(n){units.push({nodes:[n],node:n,groupKey:gr.key});});}else{units.push({nodes:gr.nodes,group:gr});}});"
            "var colStyle='grid-template-columns:200px repeat('+Math.max(units.length,1)+',minmax(0,1fr))';"
            "var head=document.createElement('div');head.className='rd-sn-row';head.style.cssText=colStyle;"
            "var lbl=document.createElement('span');lbl.className='rd-eyebrow';lbl.textContent='Test';head.appendChild(lbl);"
            "units.forEach(function(u){var b=document.createElement('button');b.type='button';if(u.group){b.className='rd-sn-group';b.textContent='\\u25B8 '+groupTitle(u.nodes);b.onclick=function(){openGroups[u.group.key]=true;render();};}else{b.className='rd-sn-hcell';b.textContent=u.node.id.replace(/^node-/,'N');if(!q){b.onclick=function(){openGroups[u.groupKey]=false;render();};}}head.appendChild(b);});list.appendChild(head);"
            "rowsSrc.forEach(function(r){var byN={};r.cells.forEach(function(c){byN[c.node]=c;});var row=document.createElement('div');row.className='rd-sn-row';row.style.cssText=colStyle;"
            "var nm=document.createElement('span');nm.className='rd-sn-label';nm.title=r.name;nm.textContent=r.name;row.appendChild(nm);"
            "units.forEach(function(u){var b=document.createElement('button');b.type='button';if(u.node){var c=byN[u.node.id];var st=c?c.status:'other';b.className='rd-sn-cell '+st;b.title=r.name+' \\u00b7 '+u.node.id+' \\u00b7 '+(c&&c.msg?c.msg:st);b.onclick=function(){if(st!=='other')openDr(u.node);};}else{var ran=u.nodes.filter(function(n){return byN[n.id]&&byN[n.id].status!=='other';});var bad=u.nodes.filter(function(n){return byN[n.id]&&byN[n.id].status==='fail';});var gst=!ran.length?'other':(bad.length?'fail':'pass');b.className='rd-sn-cell '+gst;b.textContent=!ran.length?'':(bad.length?bad.length+'/'+ran.length:ran.length+' ok');b.title=r.name+' \\u00b7 '+groupTitle(u.nodes)+' \\u00b7 '+bad.length+'/'+ran.length+' failed';b.onclick=function(){openGroups[u.group.key]=true;render();};}row.appendChild(b);});list.appendChild(row);});}"
            "root.querySelectorAll('[data-tf]').forEach(function(btn){btn.onclick=function(){testFilter=btn.getAttribute('data-tf');root.querySelectorAll('[data-tf]').forEach(function(x){x.classList.toggle('active',x===btn);});render();};});"
            "root.querySelectorAll('[data-nv]').forEach(function(btn){btn.onclick=function(){nodeView=btn.getAttribute('data-nv');root.querySelectorAll('[data-nv]').forEach(function(x){x.classList.toggle('active',x===btn);});render();};});"
            "root.querySelector('.rd-input').addEventListener('input',function(e){query=e.target.value;render();});"
            "render();})();</script>"
        )

    @staticmethod
    def _status_item_html(item: dict) -> str:
        status = html.escape(str(item.get("status", "na")))
        name = html.escape(str(item.get("name", "")))
        msg = item.get("message")
        # Hidden on a passing row, which needs no explanation, and shown on
        # every other: a caller that attached a message to a skipped or
        # excluded item wrote it for the reader, and dropping it leaves a
        # bare name that explains nothing.
        msg_html = f"<span class='sm-imsg'>{html.escape(str(msg))}</span> " if msg and status != "pass" else ""
        return (
            f"<div class='sm-item'><span class='sm-iname'>{name}</span>"
            f"<span class='sm-iright'>{msg_html}<span class='chip chip-{status}'>{status}</span></span></div>"
        )

    @staticmethod
    def _status_cell_html(cell: dict) -> str:
        status = str(cell.get("status") or "na")
        summary = cell.get("items_summary") or ""
        items = cell.get("items") or []

        if status == "na" and not items:
            # No per-item detail, so an expandable body would open on "No
            # per-item detail captured". Stays the one-line chip it has
            # always been, carrying the caller's reason when there is one.
            return (
                "<td class='sm-cell sm-na'><span class='chip chip-na'>n/a</span>"
                f"<div class='sm-count'>{html.escape(str(summary)) if summary else 'group not on node'}</div></td>"
            )

        # ``items`` holds only the real failures (build_node_record), so the cell
        # count comes from ANC's own roll-up line (items_summary); len(items)
        # would read as "0 / <#failures>" and hide the passed items.
        count_txt = summary or (f"{len(items)} failed" if items else status)

        item_rows = (
            "".join(DeckCardRenderer._status_item_html(it) for it in items)
            or "<p class='muted'>No per-item detail captured.</p>"
        )

        rendered = render_artifact_links(cell)
        links_html = f"<div class='sm-links'>{rendered}</div>" if rendered else ""

        summary_line = f"<div class='sm-summary muted'>{html.escape(str(summary))}</div>" if summary else ""

        return (
            f"<td class='sm-cell sm-{status}'><details class='sm-details'>"
            f"<summary><span class='chip chip-{status}'>{status}</span>"
            f"<span class='sm-count'>{html.escape(count_txt)}</span>"
            f"<span class='sm-caret'></span></summary>"
            f"<div class='sm-body'>{summary_line}{item_rows}{links_html}</div>"
            f"</details></td>"
        )

    @staticmethod
    def render_status_overview(_payload, _card, data):
        overview = data if isinstance(data, dict) else {}
        counts = overview.get("counts") if isinstance(overview.get("counts"), dict) else {}
        total = sum(int(counts.get(key) or 0) for key in ("pass", "fail", "na"))
        if total <= 0 and not overview.get("failures_by_node") and not overview.get("failures_by_group"):
            return "<p class='muted'>No node results recorded.</p>"
        rate = _fmt_pass_rate(overview.get("pass_rate"))
        passed = int(counts.get("pass") or 0)
        failed = int(counts.get("fail") or 0)
        na_count = int(counts.get("na") or 0)
        share = max(total, 1)
        stack = "".join(
            f"<span class='ov-stack-{key}' style='width:{100.0 * count / share:.1f}%'></span>"
            for key, count in (("pass", passed), ("fail", failed), ("na", na_count))
            if count
        )
        label = str(overview.get("group_label") or DEFAULT_GROUP_LABEL)
        unit = html.escape(f"node × {label}")
        rate_tone = "summary-stat-fail" if failed else ("summary-stat-pass" if passed else "")
        summary = (
            "<div class='summary-grid ov-stats'>"
            "<div class='summary-card'><h3>Pass rate</h3>"
            f"<div class='summary-stat {rate_tone}'>{html.escape(rate)}</div>"
            f"<div class='ov-stack'>{stack}</div>"
            f"<div class='summary-meta'>{passed} passed · {failed} failed · {na_count} n/a</div>"
            "</div>"
            f"<div class='summary-card'><h3>Passed</h3><div class='summary-stat summary-stat-pass'>{passed}</div>"
            f"<div class='summary-meta'>{unit}</div></div>"
            f"<div class='summary-card'><h3>Failed</h3><div class='summary-stat summary-stat-fail'>{failed}</div>"
            f"<div class='summary-meta'>{unit}</div></div>"
            f"<div class='summary-card'><h3>Not evaluated</h3><div class='summary-stat summary-stat-na'>{na_count}</div>"
            f"<div class='summary-meta'>{unit}</div></div>"
            "</div>"
        )
        node_table = DeckCardRenderer._failure_table(
            "Node", overview.get("failures_by_node") or [], "node", _table_dom_id(_card, "rd-by-node")
        )
        group_table = DeckCardRenderer._failure_table(
            upper_first(label), overview.get("failures_by_group") or [], "group", _table_dom_id(_card, "rd-by-group")
        )
        tables = f"<div class='overview-split'><div>{node_table}</div><div>{group_table}</div></div>"
        return summary + tables

    @staticmethod
    def _failure_table(title, rows, label_key, table_id):
        if not rows:
            return "<p class='muted'>No results.</p>"
        max_fail = max(int(row.get("fail") or 0) for row in rows if isinstance(row, dict)) or 1
        body = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            fail = int(row.get("fail") or 0)
            width = 100.0 * fail / max_fail if fail else 0
            body.append(
                "<tr>"
                f"<td>{html.escape(str(row.get(label_key, '')))}</td>"
                f"<td class='ov-fail'>{fail}"
                f"<span class='fail-track'><span class='fail-fill' style='width:{width:.0f}%'></span></span></td>"
                f"<td>{int(row.get('pass') or 0)}</td>"
                f"<td>{int(row.get('na') or 0)}</td>"
                "</tr>"
            )
        header = f"<th>{html.escape(title)}</th><th>Fail</th><th>Pass</th><th>n/a</th>"
        return paged_table_html(table_id, "overview-table", header, body)

    def render_metric_charts(self, _payload, card, data):
        charts = data if isinstance(data, dict) else {}
        metrics = [item for item in (charts.get("metrics") or []) if isinstance(item, dict)]
        series = [item for item in (charts.get("series") or []) if isinstance(item, dict)]
        heatmaps = [item for item in (charts.get("heatmaps") or []) if isinstance(item, dict)]
        if not metrics and not series and not heatmaps:
            return "<p class='muted'>No metric data recorded.</p>"
        groups = {}
        for metric in metrics:
            groups.setdefault(str(metric.get("group") or ""), {"metrics": [], "series": []})["metrics"].append(metric)
        for item in series:
            groups.setdefault(str(item.get("group") or ""), {"metrics": [], "series": []})["series"].append(item)
        parts = []
        for group, members in groups.items():
            panels = self._metric_group_panels(members["metrics"]) + self._series_group_panels(members["series"])
            if not panels:
                continue
            title = f"<h3 class='chart-group-title'>{html.escape(group)}</h3>" if group else ""
            parts.append(f"<div class='chart-group'>{title}<div class='chart-grid'>{''.join(panels)}</div></div>")
        heat_html = "".join(self._heatmap_panel(item) for item in heatmaps)
        if heat_html:
            # A card that holds only its heatmaps already names them in its section title.
            heading = (
                "" if (card or {}).get("heatmap_heading") is False else "<h3 class='chart-group-title'>Heatmaps</h3>"
            )
            parts.append(
                f"<div class='chart-group'>{heading}<div class='chart-grid chart-grid-heat'>{heat_html}</div></div>"
            )
        return "".join(parts) or "<p class='muted'>No metric data recorded.</p>"

    def _metric_group_panels(self, metrics):
        # One panel per (unit, threshold, direction) so metrics that share a gate
        # land on one axis with one threshold line instead of one chart each.
        charts = {}
        settings = []
        for metric in metrics:
            points = _metric_points(metric)
            if not points:
                continue
            threshold = _as_float(metric.get("threshold"))
            unit = str(metric.get("unit") or "")
            if not unit and threshold is None:
                settings.append((metric, points))
                continue
            key = (unit, threshold, str(metric.get("direction") or ""))
            charts.setdefault(key, []).append((metric, points))
        panels = [self._clustered_bar_panel(members) for members in charts.values()]
        if settings:
            panels.append(self._settings_panel(settings))
        return [panel for panel in panels if panel]

    def _clustered_bar_panel(self, members):
        metric0 = members[0][0]
        unit = str(metric0.get("unit") or "")
        threshold = _as_float(metric0.get("threshold"))
        direction = str(metric0.get("direction") or "")
        nodes = _ordered_nodes(point for _metric, points in members for point, _value in points)
        rollup = len(nodes) > self.MAX_BAR_NODES
        columns = []
        for metric, points in members:
            if rollup:
                point, value = _worst_point(points, direction)
                columns.append((str(metric.get("name") or "metric"), [(point, value, f"worst of {len(points)}")]))
            else:
                by_node = {str(point.get("node") or ""): (point, value) for point, value in points}
                columns.append(
                    (
                        str(metric.get("name") or "metric"),
                        [(*by_node[node], node) for node in nodes if node in by_node],
                    )
                )
        values = [value for _name, bars in columns for _point, value, _label in bars]
        if threshold is not None:
            values.append(threshold)
        domain_min, domain_max, ticks = SweepChartRenderer._display_scale(min(values), max(values))

        def pct(value):
            return SweepChartRenderer._value_pct(value, domain_min, domain_max)

        y_labels = "".join(
            f"<span class='chart-ylbl' style='bottom:{pct(tick):.2f}%'>{html.escape(fmt_num(tick))}</span>"
            for tick in ticks
        )
        grid = "".join(f"<span class='chart-hline' style='bottom:{pct(tick):.2f}%'></span>" for tick in ticks)
        prefix = _shared_prefix([name for name, _bars in columns])
        if prefix:
            columns = [(name[len(prefix) + 1 :], bars) for name, bars in columns]
        cols_html = []
        x_ticks = []
        for name, bars in columns:
            bar_html = []
            for point, value, label in bars:
                status = str(point.get("status") or "")
                bar_class = f"chart-bar-{status}" if status in ("pass", "fail", "na") else "chart-bar-accent2"
                who = str(point.get("node") or "") if rollup else label
                full_name = f"{prefix} {name}" if prefix else name
                tip = html.escape(f"{full_name} · {who}: {fmt_num(value)} {unit} ({status or 'n/a'})".strip())
                bar_html.append(
                    f"<div class='chart-bar {bar_class} chart-has-tip' style='height:{pct(value):.1f}%' "
                    f"data-tip='{tip}' tabindex='0' role='img' aria-label='{tip}'></div>"
                )
            cols_html.append(f"<div class='chart-col chart-cluster'>{''.join(bar_html)}</div>")
            x_ticks.append(f"<span class='chart-xlbl'><span class='chart-xlbl-line'>{html.escape(name)}</span></span>")
        marker = ""
        if threshold is not None:
            marker = f"<span class='chart-threshold' style='bottom:{pct(threshold):.2f}%' title='threshold'></span>"
        notes = [_threshold_note(metric0, threshold)]
        if rollup:
            notes.append(f"worst node per bar across {len(nodes)} nodes")
        elif len(nodes) > 1:
            notes.append("bars left→right: " + ", ".join(nodes))
        note_html = "".join(f"<p class='metric-note'>{html.escape(note)}</p>" for note in notes if note)
        if len(columns) == 1:
            title = str(metric0.get("name") or "metric")
        else:
            title = prefix or unit or "value"
        # A few clusters read fine at grid width; only long x-axes need the full row.
        wide = " chart-panel-wide" if len(columns) > 4 else ""
        return (
            f"<div class='chart-panel{wide}'><h3>{html.escape(title)}</h3>{note_html}"
            f"<div class='chart-viz'><div class='chart-ywrap'><div class='chart-ylabels'>{y_labels}</div></div>"
            f"<div class='chart-main'><div class='chart-plotbox'><div class='chart-hgrid' aria-hidden='true'>{grid}</div>"
            f"{marker}<div class='chart-bars'>{''.join(cols_html)}</div></div>"
            f"<div class='chart-xrow chart-xrow-cluster'>{''.join(x_ticks)}</div></div></div>"
            f"<div class='chart-unit'>{html.escape(unit)}</div></div>"
        )

    def _settings_panel(self, settings):
        nodes = _ordered_nodes(point for _metric, points in settings for point, _value in points)
        header = "<th></th>" + "".join(f"<th>{html.escape(node)}</th>" for node in nodes)
        body = []
        for metric, points in settings:
            by_node = {str(point.get("node") or ""): value for point, value in points}
            cells = "".join(
                f"<td>{html.escape(fmt_num(by_node[node]) if node in by_node else '—')}</td>" for node in nodes
            )
            body.append(f"<tr><th>{html.escape(str(metric.get('name') or 'metric'))}</th>{cells}</tr>")
        return (
            "<div class='chart-panel'><h3>Settings</h3>"
            f"{paged_table_html(self._next_table_id('rd-settings'), 'overview-table', header, body)}"
            "</div>"
        )

    def _series_group_panels(self, series):
        merged = {}
        for item in series:
            key = (str(item.get("name") or "series"), str(item.get("unit") or ""))
            merged.setdefault(key, []).append(item)
        panels = []
        for (name, unit), items in merged.items():
            lines = []
            for item in items:
                points = _series_points(item)
                if len(points) >= 2:
                    lines.append((str(item.get("node") or ""), points))
            if lines:
                panels.append(self._multi_series_panel(name, unit, lines, items[0]))
        return panels

    def _multi_series_panel(self, name, unit, lines, sample):
        total = len(lines)
        lines = lines[: self.MAX_SERIES_LINES]
        x_values = []
        for _node, points in lines:
            for x, _y in points:
                if x not in x_values:
                    x_values.append(x)
        ys = [y for _node, points in lines for _x, y in points]
        domain_min, domain_max, ticks = SweepChartRenderer._display_scale(min(ys), max(ys))

        # A narrow canvas keeps axis text legible when the panel sits in a three-column grid.
        left, right = 64, 392

        def y_of(value):
            return 180 - 160 * SweepChartRenderer._value_pct(value, domain_min, domain_max) / 100

        def x_of(x):
            return left + (right - left) * x_values.index(x) / max(1, len(x_values) - 1)

        x_label = str(sample.get("x_label") or "")
        svg = []
        for tick in ticks:
            y = y_of(tick)
            svg.append(
                f"<line x1='{left}' x2='{right}' y1='{y:.2f}' y2='{y:.2f}' stroke='var(--border)'/>"
                f"<text x='{left - 6}' y='{y:.2f}' text-anchor='end' dominant-baseline='middle'>"
                f"{html.escape(fmt_num(tick))}</text>"
            )
        step = max(1, (len(x_values) + 5) // 6)
        last = len(x_values) - 1
        for index, x in enumerate(x_values):
            ticked = index % step == 0 and (last - index >= step / 2 or index == last)
            if not ticked and index != last:
                continue
            anchor = "end" if index == last and last > 0 else ("start" if index == 0 and last > 0 else "middle")
            svg.append(f"<text x='{x_of(x):.2f}' y='202' text-anchor='{anchor}'>{html.escape(str(x))}</text>")
        legend = []
        for index, (node, points) in enumerate(lines):
            color = SERIES_COLORS[index % len(SERIES_COLORS)]
            coords = " ".join(f"{x_of(x):.2f},{y_of(y):.2f}" for x, y in points)
            svg.append(f"<polyline points='{coords}' fill='none' stroke='{color}' stroke-width='2'/>")
            for x, y in points:
                tip = html.escape(f"{node} · {x}: {fmt_num(y)} {unit}".strip())
                svg.append(
                    f"<circle cx='{x_of(x):.2f}' cy='{y_of(y):.2f}' r='3' fill='{color}' tabindex='0' "
                    f"role='img' aria-label='{tip}'><title>{tip}</title></circle>"
                )
            legend.append(
                f"<span class='series-key'><span class='series-swatch' style='background:{color}'></span>"
                f"{html.escape(node)}</span>"
            )
        more = (
            f"<span class='muted'>+{total - len(lines)} more nodes in the viewer</span>" if total > len(lines) else ""
        )
        title = f"{name} by {x_label}" if x_label else name
        return (
            f"<div class='chart-panel'><h3>{html.escape(title)}</h3>"
            f"<div class='series-legend'>{''.join(legend)}{more}</div>"
            f"<svg viewBox='0 0 400 214' role='img' aria-label='{html.escape(title)}' "
            f"style='width:100%;fill:var(--muted);font-size:11px'>{''.join(svg)}</svg>"
            f"<div class='chart-unit'>{html.escape(unit)}</div></div>"
        )

    def _heatmap_panel(self, heat):
        rows = heat.get("rows") or []
        cols = heat.get("cols") or []
        values = heat.get("values") or []
        if not rows or not cols:
            return ""
        numbers = [
            value
            for row in values
            if isinstance(row, list)
            for value in row
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        lo = min(numbers) if numbers else 0.0
        hi = max(numbers) if numbers else 1.0
        threshold = heat.get("threshold")
        try:
            threshold = float(threshold) if threshold is not None else None
        except (TypeError, ValueError):
            threshold = None
        direction = str(heat.get("direction") or "")
        # A square grid of NIC names says nothing about which axis sends and
        # which receives, so a directional fault cannot be read off it. The
        # corner cell names both axes when the data supplies them.
        row_label = str(heat.get("row_label") or "")
        col_label = str(heat.get("col_label") or "")
        if row_label or col_label:
            corner = html.escape(" \\ ".join(label for label in (row_label, col_label) if label))
            corner_html = f"<th class='hm-corner'>{corner}</th>"
        else:
            corner_html = "<th></th>"
        # A second value per cell, when the data carries one. Rendered as the
        # cell's tooltip rather than beside the number, because the grid is
        # already as wide as the cluster. Absent hover emits no attribute at
        # all, so a deck that does not use it is unchanged.
        #
        # Normalized through the shared rule and not re-derived here: this
        # renderer is the only gate for a cluster grid published through
        # ``_meta``, which build_status_matrix_datasets copies through
        # verbatim, so the two must agree on both shape and cell values.
        hover, _problem = normalize_hover(heat.get("hover"), len(rows), len(cols))
        hover = hover or []
        header = corner_html + "".join(f"<th>{html.escape(str(col))}</th>" for col in cols)
        body = []
        for index, row_name in enumerate(rows):
            row_values = values[index] if index < len(values) and isinstance(values[index], list) else []
            hover_row = hover[index] if index < len(hover) else []
            cells = []
            for col_index, col in enumerate(cols):
                value = row_values[col_index] if col_index < len(row_values) else None
                css, style = _heat_style(value, threshold, direction, lo, hi, heat.get("scale"))
                shown = "—" if value is None else fmt_num(value)
                note = str(hover_row[col_index]) if col_index < len(hover_row) else ""
                title = f" title='{html.escape(f'{row_name} → {col}: {note}')}'" if note else ""
                cells.append(f"<td class='hm-cell {css}' style='{style}'{title}>{html.escape(shown)}</td>")
            body.append(f"<tr><th>{html.escape(str(row_name))}</th>{''.join(cells)}</tr>")
        title = str(heat.get("name") or "heatmap")
        if heat.get("node"):
            title = f"{title} · {heat['node']}"
        unit = str(heat.get("unit") or "")
        unit_html = f"<div class='chart-unit'>{html.escape(unit)}</div>" if unit else ""
        return (
            f"<div class='chart-panel'><h3>{html.escape(title)}</h3>"
            f"{paged_table_html(self._next_table_id('rd-hm'), 'hm-table', header, body, wrap_class='hm-wrap')}"
            f"{unit_html}</div>"
        )

    @staticmethod
    def render_launch(_payload: dict, _card: dict, data: Any) -> str:
        return render_launch_panel_html(data or {})

    def render_line_chart(self, _payload: dict, card: dict, data: Any) -> str:
        series_cfg = card.get("series") or {}
        y_field = series_cfg.get("y_field") or "bus_bw"
        charts = data.get("charts") if isinstance(data, dict) else {}
        raw = charts.get(y_field) if isinstance(charts, dict) else None
        entries: list = []
        if isinstance(raw, dict):
            for series_list in raw.values():
                if isinstance(series_list, list):
                    entries.extend(series_list)
                elif isinstance(series_list, dict):
                    entries.append(series_list)
        elif isinstance(raw, list):
            entries = raw
        if not entries:
            return "<p class='muted'>No series data.</p>"
        entries = sorted(entries, key=lambda e: str(e.get("label", "")) if isinstance(e, dict) else "")
        total = len(entries)
        max_series = series_cfg.get("max_series", self.DEFAULT_MAX_LINE_CHART_SERIES)
        truncated = bool(max_series) and total > max_series
        if truncated:
            entries = entries[:max_series]
        parts = []
        title = card.get("title") or y_field
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            points = entry.get("points") or []
            label = entry.get("label") or title
            part = self._charts.render_series_chart(
                str(label),
                points,
                series_cfg.get("unit") or "GB/s",
                x_label=series_cfg.get("x_label") or "{x}",
            )
            if part:
                parts.append(part)
        if not parts:
            return "<p class='muted'>No series data.</p>"
        banner = (
            f"<p class='muted'>Showing {len(parts)} of {total} series charts. "
            "Full results remain in the results table and JSON export.</p>"
            if truncated
            else ""
        )
        return f"{banner}<div class='chart-grid'>{''.join(parts)}</div>"

    @staticmethod
    def render_heatmap(_payload: dict, card: dict, data: Any) -> str:
        rows = data.get("compare_rows") if isinstance(data, dict) else []
        if not rows:
            return ""
        headers = ["Collective", "Size", "Current", "Reference", "Delta %"]
        body = [
            "<tr>" + "".join(f"<td>{html.escape(str(v) if v is not None else '—')}</td>" for v in row) + "</tr>"
            for row in rows
        ]
        head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        title = card.get("title") or "Compare matrix"
        table = paged_table_html(_table_dom_id(card, "rd-compare"), "results-table", head, body)
        return f"<h3>{html.escape(title)}</h3>{table}"

    def card_renderers(self) -> dict[str, Any]:
        return {
            "run_card": self.render_run_card,
            "lifecycle_timeline": self.render_lifecycle,
            "sweep_analytics": self.render_sweep_analytics,
            "gate_matrix": self.render_gate_matrix,
            "gate_heatmap": self.render_gate_heatmap,
            "sweep_cell_cards": self.render_cell_cards,
            "table": self.render_table,
            "status_matrix": self.render_status_matrix,
            "status_overview": self.render_status_overview,
            "metric_charts": self.render_metric_charts,
            "launch_panel": self.render_launch,
            "line_chart": self.render_line_chart,
            "heatmap": self.render_heatmap,
        }

    def render_card(self, payload: dict, card: dict) -> tuple[str, str, bool]:
        """Return (section_id, html, include_in_nav)."""
        card_type = card.get("type")
        renderer = self.card_renderers().get(str(card_type))
        if renderer is None:
            return "", f"<p class='muted'>Unknown card type: {html.escape(str(card_type))}</p>", False

        bind = card.get("bind") or card_type
        data = resolve_bind(payload, bind) if "." in bind else payload.get(bind)
        if _suppressed_when_empty(card, data):
            return "", "", False

        html_body = renderer(payload, card, data)
        if not html_body:
            return "", "", False

        section_id = card.get("id") or card_type.replace("_", "-")
        title = card.get("title") or section_id.replace("-", " ").title()
        if card_type == "gate_heatmap":
            return "heatmap", html_body, True
        if card_type == "launch_panel":
            title = card.get("title") or "Launch commands"
            return (
                "launch",
                f"<section class='panel' id='launch'><h2>{html.escape(title)}</h2>{html_body}</section>",
                True,
            )
        wrapped = f"<section class='panel' id='{html.escape(section_id)}'><h2>{html.escape(title)}</h2>"
        if card_type == "gate_matrix":
            wrapped += f"<div class='matrix-wrap'>{html_body}"
            return section_id, wrapped, True
        if card_type in ("table", "sweep_cell_cards"):
            wrap_class = "results-wrap" if card_type == "table" else ""
            inner = f"<div class='{wrap_class}'>{html_body}</div>" if wrap_class else html_body
            return section_id, f"{wrapped}{inner}</section>", True
        if card_type == "status_matrix":
            return section_id, f"{wrapped}{html_body}</section>", True
        if card_type == "lifecycle_timeline":
            return section_id, f"{wrapped}<div class='tl-row'>{html_body}</div></section>", True
        if card_type == "run_card":
            return section_id, f"{wrapped}{html_body}</section>", True
        if card_type == "gate_heatmap":
            return section_id, html_body, True
        return section_id, f"{wrapped}{html_body}</section>", True

    @staticmethod
    def close_gate_matrix_section(section_html: str, heatmap_html: str) -> str:
        if not section_html:
            return heatmap_html
        if heatmap_html and "</section>" not in section_html:
            return section_html + heatmap_html + "</div></section>"
        if heatmap_html and section_html.endswith("</section>"):
            return section_html[: -len("</section>")] + heatmap_html + "</div></section>"
        return section_html


_DEFAULT_RENDERER = DeckCardRenderer()


def reset_table_ids():
    """Start table ids at 1 for the deck about to be rendered."""
    _DEFAULT_RENDERER._table_seq = 0


CARD_RENDERERS = _DEFAULT_RENDERER.card_renderers()


def render_card(payload: dict, card: dict) -> tuple[str, str, bool]:
    return _DEFAULT_RENDERER.render_card(payload, card)


def close_gate_matrix_section(section_html: str, heatmap_html: str) -> str:
    return DeckCardRenderer.close_gate_matrix_section(section_html, heatmap_html)
