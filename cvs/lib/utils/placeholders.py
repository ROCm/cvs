'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

The placeholder markers a config may carry, defined once, and the walk that finds them.

A shipped config marks a field the user must fill with ``<changeme>`` or a variant
(``<changeme-models-mount>``, ``<your-changeme>``), or with ``<auto-detect>`` or
``<detect>`` for a value read from the cluster before a run. A detected value that has
several possible answers is written as ``<ambiguous ...>``. None of them may reach a
test run, so every config check uses this one pattern.

Keys starting with ``_`` (``_comment``, ``_example_*``) are documentation, not settings,
and are skipped along with everything under them.
'''

import re

# A marker is one token: ``changeme`` inside a word-like name, so HTML attributes or a shell
# redirect such as ``cat < changeme.txt > out`` are not markers.
PLACEHOLDER_RE = re.compile(
    r'<[\w.-]*changeme[\w.-]*>|<auto-detect>|<detect>|<ambiguous(?:\s[^<>]*)?>',
    re.IGNORECASE,
)


def is_placeholder(value):
    """Whether ``value`` is a string that holds a placeholder marker."""
    return isinstance(value, str) and bool(PLACEHOLDER_RE.search(value))


class ListIndex(int):
    """A list position in a path, told apart from a dict key that happens to be an int."""


def iter_placeholders(node):
    """Yield ``(parts, text)`` for every key or value under ``node`` that holds a placeholder, in document order.

    ``parts`` is the tuple of keys (as they are in the document) and list positions
    (``ListIndex``) that leads to it, and ``text`` is the key or value holding the marker.
    A caller that edits the document needs the parts; one that prints a path passes them
    to ``format_path``.
    """
    yield from _walk(node, ())


def format_path(parts, format_key=str):
    """The dotted form of ``parts``, with ``[n]`` for list positions: ``container.env.NCCL_IB_HCA``, ``volumes[1]``."""
    path = ''
    for part in parts:
        if isinstance(part, ListIndex):
            path = f'{path}[{part}]'
        else:
            segment = format_key(part)
            path = f'{path}.{segment}' if path else segment
    return path


def find_placeholders(node, format_key=str):
    """Return the path of every key or value under ``node`` that holds a placeholder, in document order.

    Paths are dotted, with ``[n]`` for list elements (``container.env.NCCL_IB_HCA``,
    ``volumes[1]``); a placeholder in ``node`` itself has the path ``''``. ``format_key``
    turns a key into its path segment, so a caller can mask key names it must not print.
    """
    return [format_path(parts, format_key) for parts, _ in iter_placeholders(node)]


def reject_placeholders(node, what='config'):
    """Raise ValueError naming every placeholder path under ``node``; values are never echoed."""
    found = find_placeholders(node)
    if found:
        where = ', '.join(path or '(top level)' for path in found)
        raise ValueError(f"{what} has unfilled placeholders in: {where}")


def _walk(node, parts, key_reported=False):
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and key.startswith('_'):
                continue
            child = parts + (key,)
            reported = is_placeholder(key)
            if reported:
                yield child, key
            yield from _walk(value, child, reported)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk(value, parts + (ListIndex(index),))
    # A key and its own value are one field, so a value under a reported key is not listed again.
    elif is_placeholder(node) and not key_reported:
        yield parts, node
