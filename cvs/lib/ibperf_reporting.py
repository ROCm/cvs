'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Record ibperf results in the status_matrix shape the Run Deck renders. Each NIC instance is
compared with the fleet median of its run; an instance whose collection failed is kept as
unavailable. Raw per-instance results live under ``_ibperf`` so every record call rebuilds the deck.
'''

from statistics import median

BW_OUTLIER_PCT = 95
LAT_OUTLIER_RATIO = 2.0
# Latency spans three decades on a linear axis; splitting at 32 KiB keeps small messages readable.
LATENCY_SPLIT = 32 << 10
OUTLIER_RULE = (
    f"BW < {BW_OUTLIER_PCT}% of fleet median at the largest size, or p99 > {LAT_OUTLIER_RATIO:g}× median p99: "
    "flagged as outlier, does not fail"
)
UNAVAILABLE = "unavailable"
OUTLIER = "outlier"
FAILED_TESTS_GROUP = "Other tests"
# One status-only cell per Full results row, so overall_status follows the Status column.
RUN_STATUS_GROUP = "Status by run"
_CELL_STATUS = {"fail": "fail", UNAVAILABLE: "fail", "pass": "pass"}
_REASON_LIMIT = 200
# perftest's client initiates every test; read pulls data from the server.
_DIRECTION = {"read": "server → client", "lat": "client ↔ server"}
# The path every run took before path types existed; a deck holding only this path keeps its original layout.
DEFAULT_PATH = "gpu_switch_gpu"
_PATH_TEXT = {
    "loopback": "GPU to adjacent NIC",
    "nic_switch_nic": "NIC to switch to NIC",
    "gpu_switch_gpu": "GPU to switch to GPU",
}


def size_text(size):
    for base, suffix in ((1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB")):
        if size >= base and size % base == 0:
            return f"{size // base} {suffix}"
    return f"{size} B"


def _tick(size):
    return size_text(size).replace(" KiB", "K").replace(" MiB", "M").replace(" GiB", "G").replace(" ", "")


def node_names(hosts):
    """{host: "node00", ...} in cluster order, the names the run card, groups and tables use."""
    return {str(host): f"node{index:02d}" for index, host in enumerate(hosts or [])}


def _instances(per_node, fields):
    """{host: {nic: {field: float}}}, with None for an instance whose first field did not parse."""
    instances = {}
    for host, nics in per_node.items():
        for nic, metrics in nics.items():
            values = {}
            for field in fields:
                try:
                    values[field] = float(metrics[field])
                except (KeyError, TypeError, ValueError):
                    continue
            instances.setdefault(str(host), {})[str(nic)] = values if fields[0] in values else None
    return instances


def _cells(instances, field):
    return [(host, nic, m[field]) for host, nics in instances.items() for nic, m in nics.items() if m and field in m]


def _missing(instances):
    return not any(instances.values()) or any(None in nics.values() for nics in instances.values())


def _fill_missing(runs):
    """Mark an instance that another run of the same test measured, but this run did not return, as unavailable.

    Only the same test on the same path counts: ib_read_lat reports from the client side only, so its server
    nodes stay empty, and a loopback run never involves the nodes of a paired path.
    """
    known = {}
    for run, instances in runs.items():
        known.setdefault(run[:2], set()).update((host, nic) for host, nics in instances.items() for nic in nics)
    filled = {}
    for run, instances in runs.items():
        filled[run] = {host: dict(nics) for host, nics in instances.items()}
        for host, nic in known[run[:2]]:
            filled[run].setdefault(host, {}).setdefault(nic, None)
    return filled


def _remember_variant(store, variant):
    meta = store.setdefault("_meta", {})
    for key in ("hosts", "expected_results", "verify_bw", "ib_bw_test_list", "ib_lat_test_list"):
        if variant and variant.get(key) is not None:
            meta[key] = variant[key]


def record_bw_results(results_store, bw_test, msg_size, qp_count, per_node, variant=None, path_type=DEFAULT_PATH):
    """Record one bandwidth run (every node and NIC instance) and rebuild the deck."""
    _remember_variant(results_store, variant)
    raw = results_store.setdefault("_ibperf", {}).setdefault("bw", {})
    raw[f"{bw_test}|{path_type}|{qp_count}|{int(msg_size)}"] = _instances(per_node, ("bw",))
    return _rebuild(results_store)


def record_lat_results(results_store, lat_test, msg_size, per_node, variant=None, path_type=DEFAULT_PATH):
    """Record one latency run (every node and NIC instance) and rebuild the deck."""
    _remember_variant(results_store, variant)
    instances = _instances(per_node, ("t_avg", "t_typical", "t_99_pct"))
    raw = results_store.setdefault("_ibperf", {}).setdefault("lat", {})
    raw[f"{lat_test}|{path_type}|{int(msg_size)}"] = instances
    return _rebuild(results_store)


def record_path_gate(results_store, bw_test, path_type, qp_count, verdicts, variant=None):
    """Record the path-bar verdicts of one test, path and QP count (see ``verify_path_peak_bw``) and rebuild the deck.

    ``verdicts`` None (the path has no bar) records nothing.
    """
    if verdicts is None:
        return results_store
    _remember_variant(results_store, variant)
    raw = results_store.setdefault("_ibperf", {}).setdefault("gates", {})
    raw[f"{bw_test}|{path_type}|{qp_count}"] = [dict(verdict) for verdict in verdicts]
    return _rebuild(results_store)


def _ordered(names, preferred):
    return sorted(names, key=lambda name: (preferred.index(name) if name in preferred else len(preferred), name))


def _short_test(test):
    return test.removeprefix("ib_").rsplit("_", 1)[0]


def _title(test, pairs, path=None):
    direction = _DIRECTION["lat"] if test.endswith("_lat") else _DIRECTION.get(_short_test(test), "client → server")
    if path == "loopback":
        return f"{test} · {_PATH_TEXT[path]}, {pairs} node{'' if pairs == 1 else 's'}"
    where = f"{_PATH_TEXT.get(path, path)}, " if path else ""
    return f"{test} · {where}{direction}, {pairs} node pair{'' if pairs == 1 else 's'}"


def _gate_label(test, path, qp):
    return f"{test} · {path} · QP {qp} · peak vs bar"


def _threshold(expected, test, size, qp):
    try:
        return float(expected[test][str(size)][str(qp)])
    except (KeyError, TypeError, ValueError):
        return None


def _series(name, unit, points):
    return {"name": name, "unit": unit, "x_label": "message size", "points": points}


def _is_bw(run):
    """Bandwidth runs are (test, path, qp, size); latency runs are (test, path, size)."""
    return len(run) == 4


class _Deck:
    def __init__(self, store):
        self.meta = store.get("_meta") or {}
        self.expected = self.meta.get("expected_results") or {}
        self.verify = "true" in str(self.meta.get("verify_bw", "")).lower()
        raw = store.get("_ibperf") or {}
        self.bw = {}
        for key, instances in (raw.get("bw") or {}).items():
            test, path, qp, size = key.split("|")
            self.bw[(test, path, qp, int(size))] = instances
        self.lat = {}
        for key, instances in (raw.get("lat") or {}).items():
            test, path, size = key.split("|")
            self.lat[(test, path, int(size))] = instances
        self.gates = {}
        for key, verdicts in (raw.get("gates") or {}).items():
            test, path, qp = key.split("|")
            self.gates[(test, path, qp)] = verdicts
        self.bw, self.lat = _fill_missing(self.bw), _fill_missing(self.lat)
        hosts = list(self.meta.get("hosts") or [])
        for instances in list(self.bw.values()) + list(self.lat.values()):
            hosts.extend(host for host in instances if host not in hosts)
        self.names = node_names(hosts)
        # The suite pairs nodes in cluster order: an even index serves, the next one is its client.
        self.peer = {host: hosts[i ^ 1] for i, host in enumerate(hosts) if (i ^ 1) < len(hosts)}
        self.paths = _ordered({run[1] for run in list(self.bw) + list(self.lat)}, list(_PATH_TEXT))
        self.show_path = self.paths != [DEFAULT_PATH]
        self.bw_tests = _ordered({run[0] for run in self.bw}, list(self.meta.get("ib_bw_test_list") or []))
        self.lat_tests = _ordered({run[0] for run in self.lat}, list(self.meta.get("ib_lat_test_list") or []))
        self.qps = sorted({run[2] for run in self.bw}, key=int)
        self.median = {}
        for run, instances in self.bw.items():
            values = [v for _h, _n, v in _cells(instances, "bw")]
            self.median[run] = median(values) if values else None
        self.largest = {}
        for run in self.bw:
            self.largest[run[1]] = max(run[3], self.largest.get(run[1], run[3]))

    def name(self, host):
        return self.names.get(host, host)

    def _bw_status(self, run):
        """A threshold miss (with verify_bw on) fails, missing data is unavailable, an outlier is only flagged."""
        test, path, qp, size = run
        limit = _threshold(self.expected, test, size, qp)
        values = [v for _h, _n, v in _cells(self.bw[run], "bw")]
        if self.verify and limit is not None and any(v < limit for v in values):
            return "fail"
        if _missing(self.bw[run]):
            return UNAVAILABLE
        med = self.median[run]
        if size == self.largest[path] and med and any(100 * v / med < BW_OUTLIER_PCT for v in values):
            return OUTLIER
        return "pass" if self.verify and limit is not None else "—"

    def _lat_status(self, run):
        if _missing(self.lat[run]):
            return UNAVAILABLE
        p99 = [v for _h, _n, v in _cells(self.lat[run], "t_99_pct")]
        med = median(p99) if p99 else 0
        return OUTLIER if med and max(p99) / med > LAT_OUTLIER_RATIO else "—"

    def _status(self, run):
        return self._bw_status(run) if _is_bw(run) else self._lat_status(run)

    def _runs(self):
        """Bandwidth runs, then latency runs, in Full results order: test, path, QP, then size."""
        for test in self.bw_tests:
            for path in self.paths:
                for qp in self.qps:
                    for size in sorted(s for t, p, q, s in self.bw if (t, p, q) == (test, path, qp)):
                        yield (test, path, qp, size)
        for test in self.lat_tests:
            for path in self.paths:
                for size in sorted(s for t, p, s in self.lat if (t, p) == (test, path)):
                    yield (test, path, size)

    def _bw_cell(self, test, path, qp):
        runs = [(test, path, qp, s) for s in sorted(s for t, p, q, s in self.bw if (t, p, q) == (test, path, qp))]
        measured = [run for run in runs if self.median[run] is not None]
        median_points = [[_tick(run[3]), round(self.median[run], 2)] for run in measured]
        slowest = [[_tick(run[3]), round(min(v for _h, _n, v in _cells(self.bw[run], "bw")), 2)] for run in measured]
        return {
            "status": "na",
            "series": [
                _series("Bandwidth, median NIC", "Gbit/s", median_points),
                _series("Bandwidth, slowest NIC", "Gbit/s", slowest),
            ],
        }

    def _lat_cells(self, test, path):
        sizes = sorted(s for t, p, s in self.lat if (t, p) == (test, path))
        lines = {
            "median typical": ("t_typical", median),
            "median p99": ("t_99_pct", median),
            "worst NIC p99": ("t_99_pct", max),
        }
        cells = {}
        for label, (field, pick) in lines.items():
            points = []
            for size in sizes:
                values = [v for _h, _n, v in _cells(self.lat[(test, path, size)], field)]
                if values:
                    points.append((size, round(pick(values), 2)))
            small = [[_tick(s), v] for s, v in points if s <= LATENCY_SPLIT]
            large = [[_tick(s), v] for s, v in points if s >= LATENCY_SPLIT]
            cells[label] = {
                "status": "na",
                "series": [
                    _series(f"Latency, up to {size_text(LATENCY_SPLIT)}", "µs", small),
                    _series(f"Latency, from {size_text(LATENCY_SPLIT)}", "µs", large),
                ],
            }
        return cells

    def heatmaps(self):
        """One heatmap per path: worst % of fleet median per node x NIC at that path's largest size."""
        return [self._heatmap(path) for path in self.paths if path in self.largest]

    def _heatmap(self, path):
        big = self.largest[path]
        runs = [(t, path, q, big) for t in self.bw_tests for q in self.qps if (t, path, q, big) in self.bw]
        hosts = sorted({h for run in runs for h in self.bw[run]}, key=self.name)
        nics = sorted({n for run in runs for nics in self.bw[run].values() for n in nics}, key=int)
        values = []
        for host in hosts:
            row = []
            for nic in nics:
                found = [(run, self.bw[run][host][nic]) for run in runs if nic in self.bw[run].get(host, {})]
                pcts = [None if m is None else 100 * m["bw"] / self.median[run] for run, m in found]
                if None in pcts:
                    row.append(UNAVAILABLE)
                else:
                    row.append(round(min(pcts), 1) if pcts else None)
            values.append(row)
        where = f" on {_PATH_TEXT.get(path, path)}" if self.show_path else ""
        return {
            "name": f"NIC bandwidth at {size_text(big)}{where}, worst % of fleet median over every test and QP",
            "unit": f"% of the median NIC for the same test and QP · red below {BW_OUTLIER_PCT}%",
            "rows": [f"{self.name(h)} ↔ {self.name(self.peer[h])}" if h in self.peer else self.name(h) for h in hosts],
            "cols": [f"NIC {nic}" for nic in nics],
            "values": values,
            "threshold": BW_OUTLIER_PCT,
            "direction": "higher",
        }

    def _node_count(self, path):
        hosts = {h for run, inst in list(self.bw.items()) + list(self.lat.items()) if run[1] == path for h in inst}
        return len(hosts)

    def groups(self):
        groups = {}
        for test in self.bw_tests:
            for path in self.paths:
                nodes = {
                    f"QP {qp}": self._bw_cell(test, path, qp)
                    for qp in self.qps
                    if any((t, p, q) == (test, path, qp) for t, p, q, _s in self.bw)
                }
                if nodes:
                    groups[self._group_title(test, path)] = {"nodes": nodes}
        for test in self.lat_tests:
            for path in self.paths:
                if any((t, p) == (test, path) for t, p, _s in self.lat):
                    groups[self._group_title(test, path)] = {"nodes": self._lat_cells(test, path)}
        verdicts = {}
        for run in self._runs():
            status = self._status(run)
            if status in _CELL_STATUS:
                path_part = [run[1]] if self.show_path else []
                qp_part = [f"QP {run[2]}"] if _is_bw(run) else []
                label = " · ".join([run[0]] + path_part + qp_part + [_tick(run[-1])])
                verdicts[label] = {"status": _CELL_STATUS[status]}
        for (test, path, qp), gate in self.gates.items():
            if gate:
                verdicts[_gate_label(test, path, qp)] = {"status": "pass" if all(v["ok"] for v in gate) else "fail"}
        if verdicts:
            groups[RUN_STATUS_GROUP] = {"nodes": verdicts}
        return groups

    def _group_title(self, test, path):
        if not self.show_path:
            return _title(test, len(self.names) // 2)
        count = self._node_count(path)
        return _title(test, count if path == "loopback" else count // 2, path)

    def path_gates(self):
        """One row per gated GPU instance: its peak bandwidth over the sweep against the bar for its path."""
        rows = []
        for (test, path, qp), gate in sorted(self.gates.items()):
            for verdict in gate:
                rows.append(
                    [
                        test,
                        path,
                        qp,
                        self.name(verdict["node"]),
                        verdict["instance"],
                        f"{verdict['speed'] // 1000}G" if verdict["speed"] else "unreadable",
                        round(verdict["peak"], 2),
                        _tick(verdict["size"]),
                        "none" if verdict["bar"] is None else f"{verdict['bar']:g}",
                        "pass" if verdict["ok"] else "fail",
                    ]
                )
        if not rows:
            return {}
        return {
            "headers": ["Test", "Path", "QP", "Node", "NIC", "NIC speed", "Peak BW", "At size", "Bar", "Status"],
            "units": [None, None, None, None, None, None, "Gbit/s", None, "Gbit/s", None],
            "align": ["left"] * 6 + ["right", "left", "right", "left"],
            "rows": rows,
        }

    def results_table(self):
        """One row per bandwidth test x path x QP x message size, then per latency test x path x message size."""
        rows = []
        for run in self._runs():
            status = self._status(run)
            if _is_bw(run):
                test, _path, qp, size = run
                cells = _cells(self.bw[run], "bw")
                low = median_bw = slowest = "—"
                if cells:
                    value, host, nic = min((v, h, n) for h, n, v in cells)
                    low, median_bw, slowest = (
                        round(value, 2),
                        round(self.median[run], 2),
                        f"{self.name(host)} NIC {nic}",
                    )
                limit = _threshold(self.expected, test, size, qp)
                limit_text = "—" if limit is None else f"{limit:g}"
                row = [test, qp, _tick(size), median_bw, low, slowest, "—", "—", "—", limit_text, status, len(cells)]
            else:
                test, _path, size = run
                instances = self.lat[run]
                typical = [v for _h, _n, v in _cells(instances, "t_typical")]
                p99 = [v for _h, _n, v in _cells(instances, "t_99_pct")]
                row = (
                    [test, "—", _tick(size), "—", "—", "—"]
                    + [round(median(v), 2) if v else "—" for v in (typical, p99)]
                    + [round(max(p99), 2) if p99 else "—", "—", status, len(_cells(instances, "t_avg"))]
                )
            if self.show_path:
                row.insert(1, run[1])
            rows.append(row)
        headers = [
            "Test",
            "QP",
            "Message size",
            "Median BW",
            "Min BW",
            "Slowest NIC",
            "Median typical",
            "Median p99",
            "Worst p99",
            "BW threshold",
            "Status",
            "NICs",
        ]
        units = [None, None, None, "Gbit/s", "Gbit/s", None, "µs", "µs", "µs", "Gbit/s", None, None]
        align = ["left"] + ["right"] * 4 + ["left"] + ["right"] * 4 + ["left", "right"]
        if self.show_path:
            headers.insert(1, "Path")
            units.insert(1, None)
            align.insert(1, "left")
        return {"headers": headers, "units": units, "align": align, "rows": rows}


def _rebuild(store):
    deck = _Deck(store)
    store["groups"] = deck.groups()
    store["_meta"]["results_table"] = deck.results_table()
    store["_meta"]["nic_grid"] = {"heatmaps": deck.heatmaps()} if deck.bw else {}
    store["_meta"]["path_gates"] = deck.path_gates()
    failed = (store.get("_ibperf") or {}).get("failed_tests") or {}
    if failed:
        store["groups"][FAILED_TESTS_GROUP] = {"nodes": {name: {"status": "fail"} for name in failed}}
        store["_meta"]["failed_tests"] = {
            "headers": ["Test", "Phase", "Reason"],
            "rows": [[name, entry["phase"], entry["reason"]] for name, entry in failed.items()],
        }
    return store


def record_test_failure(results_store, test_name, phase, reason):
    """Record a failed or errored test so the deck fails and lists it, including tests it does not chart."""
    reason = " ".join(str(reason).split())
    if len(reason) > _REASON_LIMIT:
        reason = reason[: _REASON_LIMIT - 1] + "…"
    results_store.setdefault("_meta", {})
    failed = results_store.setdefault("_ibperf", {}).setdefault("failed_tests", {})
    failed.setdefault(str(test_name), {"phase": phase, "reason": reason})
    return _rebuild(results_store)


__all__ = [
    "OUTLIER_RULE",
    "UNAVAILABLE",
    "node_names",
    "record_bw_results",
    "record_lat_results",
    "record_path_gate",
    "record_test_failure",
    "size_text",
]
