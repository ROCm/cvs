'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Compare each node of a group with its peers.

The reference is the value held by more than half of the group. With no such
majority, every node is listed with the values seen, because no node can be named
the odd one out.
'''

DRIFT_WARN = 'warn'
DRIFT_FAIL = 'fail'
DRIFT_OFF = 'off'
DRIFT_CHOICES = (DRIFT_WARN, DRIFT_FAIL, DRIFT_OFF)


def format_value(value):
    if value is None:
        return 'absent'
    if isinstance(value, (list, tuple, set)):
        items = sorted(value, key=str) if isinstance(value, set) else value
        return ','.join(str(item) for item in items) if items else 'none'
    return str(value)


def _same(first, second, tolerance):
    '''Equal, or numbers within ``tolerance`` of ``first`` as a fraction of it. Booleans are never compared as numbers.'''
    numeric = (int, float)
    if (
        tolerance
        and isinstance(first, numeric)
        and isinstance(second, numeric)
        and not isinstance(first, bool)
        and not isinstance(second, bool)
        and first
    ):
        return abs(first - second) <= abs(first) * tolerance
    return first == second


def _buckets(values, tolerance):
    '''Group nodes by value. Return ``[[value, [node, ...]], ...]``, largest first.'''
    buckets = []
    for node, value in values.items():
        for bucket in buckets:
            if _same(bucket[0], value, tolerance):
                bucket[1].append(node)
                break
        else:
            buckets.append([value, [node]])
    buckets.sort(key=lambda bucket: -len(bucket[1]))
    return buckets


def group_drift(signatures, scope, tolerances=None):
    '''Compare the signatures of the nodes in one group.

    ``signatures`` is ``{node: {field: value}}``; a field a node lacks counts as absent.
    ``scope`` is the phrase that names the group, for example ``in the cluster`` or ``in profile gpu-a``.
    ``tolerances`` maps a field to the relative difference that still counts as equal.

    Return ``({node: [message, ...]}, note)``. ``note`` is set when the group has one
    node and nothing was compared.
    '''
    nodes = sorted(signatures)
    total = len(nodes)
    if total < 2:
        return {}, f'Drift not checked: {nodes[0]} is the only node {scope}'
    tolerances = tolerances or {}
    fields = []
    for node in nodes:
        for field in signatures[node]:
            if field not in fields:
                fields.append(field)
    messages = {}
    for field in fields:
        values = {node: signatures[node].get(field) for node in nodes}
        buckets = _buckets(values, tolerances.get(field))
        if len(buckets) < 2:
            continue
        reference, reference_nodes = buckets[0]
        if len(reference_nodes) * 2 > total:
            for value, members in buckets[1:]:
                for node in members:
                    messages.setdefault(node, []).append(
                        f'{field} {format_value(value)} differs from {len(reference_nodes)}/{total} nodes '
                        f'{scope} ({format_value(reference)})'
                    )
        else:
            seen = ', '.join(f'{format_value(value)} on {len(members)} node(s)' for value, members in buckets)
            for node in nodes:
                messages.setdefault(node, []).append(f'{field} differs across the nodes {scope}: {seen}')
    return messages, ''
