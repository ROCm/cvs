'''
Copyright 2025 Advanced Micro Devices Inc.
All rights reserved.

The node -> NIC -> switch-port picture, drawn as inline SVG.

Identity is carried by geometry and labels, never by colour alone: which box an
edge lands in says which switch a NIC reaches, and each edge's port is written
next to it. Nothing here needs a palette, so nothing here can misuse one.

A cluster big enough that the drawing would be unreadable gets the same facts
as a grouped table instead. The cut-off is on edge count rather than node
count, because a two-node cluster with sixteen NICs each is as dense as a
sixteen-node cluster with two.
'''

import html

# Past this many node-to-switch edges the drawing stops being a picture and
# starts being a thicket; the table says the same thing and stays readable.
MAX_EDGES = 96

_NODE_W = 250
_NODE_GAP = 26
_ROW_H = 17
_NODE_TOP = 150
_SWITCH_TOP = 26
_SWITCH_H = 34


def edge_count(diagram):
    return sum(len(node['links']) for node in (diagram or {}).get('nodes') or [])


def render(diagram):
    """Return the diagram as SVG, or as a table when it is too dense to draw."""
    nodes = (diagram or {}).get('nodes') or []
    switches = (diagram or {}).get('switches') or []
    if not nodes or not switches:
        return ''
    if edge_count(diagram) > MAX_EDGES:
        return _table(nodes)
    return _svg(nodes, switches)


def _switch_centers(switches, width):
    step = width / len(switches)
    return {entry['label']: step * (index + 0.5) for index, entry in enumerate(switches)}


def _svg(nodes, switches):
    row_width = len(nodes) * (_NODE_W + _NODE_GAP)
    width = max(760, row_width)
    # A two-node cluster does not fill the minimum canvas, so the node row is
    # centred under the switches rather than left against the edge.
    margin = (width - row_width) / 2
    tallest = max(len(node['links']) for node in nodes)
    height = _NODE_TOP + 34 + tallest * _ROW_H + 24
    centers = _switch_centers(switches, width)
    parts = []

    switch_w = min(300, (width / len(switches)) - 20)
    for entry in switches:
        cx = centers[entry['label']]
        left = cx - switch_w / 2
        parts.append(
            f"<rect x='{left:.1f}' y='{_SWITCH_TOP}' width='{switch_w:.1f}' height='{_SWITCH_H}' rx='6' "
            f"class='wd-switch'/>"
            f"<text x='{cx:.1f}' y='{_SWITCH_TOP + 15}' class='wd-switch-t'>{html.escape(entry['label'])}</text>"
            f"<text x='{cx:.1f}' y='{_SWITCH_TOP + 28}' class='wd-sub'>{entry['links']} cluster NICs</text>"
        )

    for index, node in enumerate(nodes):
        left = margin + index * (_NODE_W + _NODE_GAP) + _NODE_GAP / 2
        links = node['links']
        node_h = 26 + len(links) * _ROW_H
        parts.append(
            f"<rect x='{left:.1f}' y='{_NODE_TOP}' width='{_NODE_W}' height='{node_h}' rx='8' class='wd-node'/>"
            f"<text x='{left + _NODE_W / 2:.1f}' y='{_NODE_TOP + 17}' class='wd-node-t'>"
            f"{html.escape(str(node['label']))}</text>"
        )
        for row, link in enumerate(links):
            anchor = left + _NODE_W * (row + 0.5) / len(links)
            cx = centers.get(link['switch'])
            if cx is not None:
                parts.append(
                    f"<path d='M {anchor:.1f} {_NODE_TOP} C {anchor:.1f} {_NODE_TOP - 46}, "
                    f"{cx:.1f} {_SWITCH_TOP + _SWITCH_H + 46}, {cx:.1f} {_SWITCH_TOP + _SWITCH_H}' class='wd-edge'/>"
                )
            gpu = '' if link.get('gpu') is None else f"GPU {link['gpu']} · "
            text = f"{gpu}{link['nic']} → {link['port'] or 'no port'}"
            parts.append(
                f"<text x='{left + 10:.1f}' y='{_NODE_TOP + 26 + row * _ROW_H + 9}' class='wd-row'>"
                f"{html.escape(text)}</text>"
            )

    return (
        f"<div class='wd-wrap'><svg viewBox='0 0 {width:.0f} {height:.0f}' role='img' "
        f"aria-label='Node to switch wiring' class='wd-svg'>{''.join(parts)}</svg></div>"
    )


def _table(nodes):
    rows = []
    for node in nodes:
        for link in node['links']:
            gpu = '' if link.get('gpu') is None else str(link['gpu'])
            cells = (node['label'], gpu, link['nic'], link.get('netdev', ''), link['switch'], link['port'])
            rows.append('<tr>' + ''.join(f'<td>{html.escape(str(cell))}</td>' for cell in cells) + '</tr>')
    header = ''.join(f'<th>{name}</th>' for name in ('Node', 'GPU', 'NIC', 'Netdev', 'Switch', 'Port'))
    return (
        f"<p class='muted'>Too many links to draw; the same wiring as a table.</p>"
        f"<div class='hm-wrap'><table class='hm-table'><thead><tr>{header}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
