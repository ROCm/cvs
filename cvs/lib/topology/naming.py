"""One display name per node, resolved once and used by every topology card.

The cluster file is keyed by address on every sample CVS ships, so that is what
``orch`` returns and what the deck joins its groups, tables and grids on. The
key has to stay the address for the join to work; only what a reader sees
changes. Resolving that here, rather than per card, is what stops six cards
from each growing their own idea of what a node is called.
"""

REACHABLE_TAG = 'SSH_OK'


def build_probe_cmd():
    """Ask for reachability and the node's own name in one round trip."""
    return f"printf '{REACHABLE_TAG} %s\\n' \"$(hostname -s 2>/dev/null)\""


def parse_probe_output(text):
    """Return ``(reachable, hostname)`` for one node's probe output."""
    for line in str(text or '').splitlines():
        parts = line.split()
        if parts and parts[0] == REACHABLE_TAG:
            return True, parts[1] if len(parts) > 1 else ''
    return False, ''


def resolve(hostnames):
    """Map each node to the name to show for it, dropping names that cannot identify one.

    A blank name, or one shared by two nodes, is left out: showing the same
    label on two rows of a cluster grid is worse than showing the addresses
    that at least tell them apart. The address remains available everywhere a
    label is shown, so nothing is lost by declining to rename.
    """
    seen = {}
    for node, name in (hostnames or {}).items():
        text = str(name or '').strip()
        if text:
            seen.setdefault(text, []).append(node)
    return {nodes[0]: name for name, nodes in seen.items() if len(nodes) == 1}


def node_label(names, node):
    """The name to show for ``node``, falling back to the node key itself."""
    return (names or {}).get(node) or str(node)


def nic_label(names, node, nic):
    """A ``node:nic`` axis label using the node's display name."""
    return f'{node_label(names, node)}:{nic}'
