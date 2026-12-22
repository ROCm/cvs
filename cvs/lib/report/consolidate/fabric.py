'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Node-by-rail fabric summary for the consolidated report, built from a
``topology_validation`` Run Deck.
'''

from statistics import median


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _as_list(value):
    return value if isinstance(value, list) else []


def _rail_label(raw):
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return None
    return "R%s" % text if text.isdigit() else text


def _rail_sort_key(label):
    if label.startswith("R") and label[1:].isdigit():
        return (0, int(label[1:]), label)
    return (1, 0, label)


def _find_nic_heatmap(status_matrix):
    meta = _as_dict(status_matrix.get("meta"))
    nic_grid = _as_dict(meta.get("nic_grid"))
    for heat in _as_list(nic_grid.get("heatmaps")):
        if isinstance(heat, dict) and heat.get("name") == "NIC to NIC bandwidth":
            return heat
    return None


def _nic_bandwidth_by_endpoint(heatmap):
    '''Median cross-node bandwidth (% of cluster median) per (node, nic).

    Using each NIC's median across its cross-node peers attributes a slow NIC
    to its own node rather than blaming healthy peers that happen to measure
    against it.
    '''
    if not heatmap:
        return {}
    rows = _as_list(heatmap.get("rows"))
    cols = _as_list(heatmap.get("cols"))
    values = _as_list(heatmap.get("values"))
    outgoing = {}
    incoming = {}
    for row_idx, src in enumerate(rows):
        if row_idx >= len(values) or not isinstance(values[row_idx], list):
            continue
        row_vals = values[row_idx]
        for col_idx, dst in enumerate(cols):
            if col_idx >= len(row_vals):
                continue
            val = row_vals[col_idx]
            if isinstance(val, (int, float)):
                outgoing.setdefault(str(src), []).append(float(val))
                incoming.setdefault(str(dst), []).append(float(val))
    result = {}
    for endpoint in set(outgoing) | set(incoming):
        samples = outgoing.get(endpoint) or incoming.get(endpoint) or []
        if samples:
            result[endpoint] = round(median(samples), 1)
    return result


def _parse_rail_map(tables):
    '''Read (node, rail) -> {nics, switch} from ``rail_map`` by header name.

    Indexing by header name keeps this compatible with both 9-column and
    8-column ``rail_map`` tables.
    '''
    table = _as_dict(tables.get("rail_map"))
    headers = [str(h).strip() for h in _as_list(table.get("headers"))]
    col = {name: idx for idx, name in enumerate(headers)}
    required = ("Node", "NIC", "Rail #")
    if any(name not in col for name in required):
        return {}
    by_node = {}
    for row in _as_list(table.get("rows")):
        if not isinstance(row, list) or len(row) <= max(col[k] for k in required):
            continue
        node = str(row[col["Node"]]).strip()
        nic = str(row[col["NIC"]]).strip()
        rail = _rail_label(row[col["Rail #"]])
        if not node or not nic or not rail:
            continue
        switch_idx = col.get("Switch")
        switch = str(row[switch_idx]).strip() if switch_idx is not None and switch_idx < len(row) else ""
        entry = by_node.setdefault(node, {}).setdefault(rail, {"nics": [], "switch": switch})
        if nic not in entry["nics"]:
            entry["nics"].append(nic)
        if switch and not entry["switch"]:
            entry["switch"] = switch
    return by_node


def _failed_nics_from_rail_group(node_cell):
    failed = {}
    for item in _as_list(_as_dict(node_cell).get("items")):
        if not isinstance(item, dict) or item.get("status") != "fail":
            continue
        name = str(item.get("name") or "")
        nic = name.split(" ", 1)[0].strip()
        if nic:
            failed[nic] = str(item.get("message") or "rail validation failed")
    return failed


def _excluded_nics_from_bw_group(node_cell):
    excluded = {}
    for item in _as_list(_as_dict(node_cell).get("items")):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        if name.endswith(" excluded"):
            nic = name[: -len(" excluded")].strip()
            excluded[nic] = str(item.get("message") or "excluded from bandwidth measurement")
    return excluded


def build_fabric(suites):
    '''Return the consolidated ``fabric`` summary dict, or ``None`` if no topology deck ran.'''
    topo = next((s for s in suites if s.get("suite_id") == "topology_validation" and s.get("_deck")), None)
    if not topo:
        return None
    datasets = _as_dict(topo["_deck"].get("datasets"))
    sm = _as_dict(datasets.get("status_matrix"))
    if not sm:
        return None

    tables = _as_dict(sm.get("tables"))
    grid = _as_dict(sm.get("grid"))
    heatmap = _find_nic_heatmap(sm)
    threshold = heatmap.get("threshold") if isinstance(heatmap, dict) else None
    unit = (heatmap.get("unit") if isinstance(heatmap, dict) else None) or "% of median"
    bw_by_ep = _nic_bandwidth_by_endpoint(heatmap)
    rail_map = _parse_rail_map(tables)

    all_rails = sorted({rail for node_rails in rail_map.values() for rail in node_rails}, key=_rail_sort_key)
    all_nodes = sorted(set(grid) | set(rail_map))
    if not all_nodes:
        return None

    node_rows = []
    for node in all_nodes:
        groups = _as_dict(grid.get(node))
        rail_cell = _as_dict(groups.get("rail_validation"))
        bw_cell = _as_dict(groups.get("nic_bandwidth"))
        rail_group_status = str(rail_cell.get("status") or "na").lower()
        failed_nics = _failed_nics_from_rail_group(rail_cell)
        excluded_nics = _excluded_nics_from_bw_group(bw_cell)

        rails_out = {}
        node_has_fail = False
        node_has_pass = False
        for rail in all_rails:
            info = rail_map.get(node, {}).get(rail)
            if not info:
                rails_out[rail] = {
                    "status": "na",
                    "link_status": "na",
                    "bw_pct": None,
                    "nics": [],
                    "switch": "",
                    "reason": "no NIC mapped to this rail",
                }
                continue
            nics = info["nics"]
            nic_fail_reasons = [failed_nics[n] for n in nics if n in failed_nics]
            if nic_fail_reasons:
                link_status = "fail"
            elif rail_group_status == "na":
                link_status = "na"
            else:
                link_status = "pass"

            bw_samples = [bw_by_ep["%s:%s" % (node, n)] for n in nics if "%s:%s" % (node, n) in bw_by_ep]
            bw_pct = round(min(bw_samples), 1) if bw_samples else None

            reasons = list(nic_fail_reasons)
            if bw_pct is None:
                excl = [excluded_nics[n] for n in nics if n in excluded_nics]
                reasons.extend(excl or ["bandwidth not measured"])
            elif threshold is not None and bw_pct < threshold:
                reasons.append("bandwidth %.1f%% below %.1f%% threshold" % (bw_pct, float(threshold)))

            if link_status == "fail" or (bw_pct is not None and threshold is not None and bw_pct < threshold):
                cell_status = "fail"
                node_has_fail = True
            elif bw_pct is None:
                # Never report an unmeasured link as a pass.
                cell_status = "na"
            else:
                cell_status = "pass"
                node_has_pass = True

            rails_out[rail] = {
                "status": cell_status,
                "link_status": link_status,
                "bw_pct": bw_pct,
                "nics": nics,
                "switch": info["switch"],
                "reason": "; ".join(reasons),
            }

        node_status = "fail" if node_has_fail else ("pass" if node_has_pass else "na")
        node_rows.append({"node": node, "status": node_status, "rails": rails_out})

    return {
        "suite_id": "topology_validation",
        "suite_url": topo.get("suiteUrl"),
        "status": topo.get("status", "unknown"),
        "threshold_pct": threshold,
        "unit": unit,
        "rails": all_rails,
        "nodes": node_rows,
    }
