'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import re
from collections import namedtuple

DEFAULT_WORKSPACE_TARGET = "/cvs/workspace"
DEFAULT_AGENT_PORT = 8470
DEFAULT_NODE_WAIT = "30m"
DEFAULT_TTL = "60s"
INFINITY = "infinity"

_DURATION_UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
_DURATION_RE = re.compile(r"^(\d+)([smhd])$")
_WORKSPACE_KINDS = ("pvc", "nfs", "hostpath")
_TOLERATION_EFFECTS = ("NoSchedule", "PreferNoSchedule", "NoExecute")

Workspace = namedtuple("Workspace", ["kind", "value", "export", "target"])


class SpecError(ValueError):
    """A flag value that generate cannot use. The message names the flag."""


def parse_duration(text, flag, allow_infinity=False):
    """Parse '30m', '90s', '1h' or '2d' into seconds.

    '0' means no limit and returns 0. With allow_infinity, 'infinity' returns None.
    """
    value = str(text).strip()
    if value == "0":
        return 0
    if allow_infinity and value == INFINITY:
        return None
    match = _DURATION_RE.match(value)
    if not match:
        allowed = "a number with a unit s, m, h or d (such as 30m), or 0"
        if allow_infinity:
            allowed += f", or {INFINITY}"
        raise SpecError(f"{flag} {value!r}: expected {allowed}")
    number, unit = match.groups()
    return int(number) * dict(_DURATION_UNITS)[unit]


def format_duration(seconds):
    """Write seconds in the largest unit that divides them, such as 1800 -> '30m'."""
    if seconds == 0:
        return "0"
    for unit, size in _DURATION_UNITS:
        if seconds % size == 0:
            return f"{seconds // size}{unit}"


def parse_workspace(text):
    """Parse --workspace: pvc=<claim>, nfs=<server>,export=<path>, or hostpath=<path>."""
    head, _, rest = str(text).partition(",")
    kind, sep, value = head.partition("=")
    if not sep or kind not in _WORKSPACE_KINDS or not value:
        raise SpecError(f"--workspace {text!r}: expected pvc=<claim>, nfs=<server>,export=<path> or hostpath=<path>")
    options = {}
    for item in filter(None, rest.split(",")):
        key, sep, option = item.partition("=")
        if not sep or not option or key != "export":
            raise SpecError(f"--workspace {text!r}: unknown option {item!r}")
        options[key] = option
    export = options.get("export")
    if kind == "nfs" and not export:
        raise SpecError(f"--workspace {text!r}: nfs needs export=<path>")
    if kind != "nfs" and export:
        raise SpecError(f"--workspace {text!r}: export= applies only to nfs")
    if kind in ("hostpath", "nfs") and not (export or value).startswith("/"):
        raise SpecError(f"--workspace {text!r}: the path must be absolute")
    return Workspace(kind, value, export, DEFAULT_WORKSPACE_TARGET)


def parse_node_selector(items):
    """Parse repeated --node-selector key=value flags into a dict."""
    selector = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SpecError(f"--node-selector {item!r}: expected key=value")
        selector[key] = value
    return selector


def parse_toleration(text):
    """Parse --toleration key=value:effect, or key:effect to tolerate any value."""
    pair, sep, effect = str(text).rpartition(":")
    if not sep or effect not in _TOLERATION_EFFECTS:
        raise SpecError(
            f"--toleration {text!r}: expected key=value:effect, effect one of {', '.join(_TOLERATION_EFFECTS)}"
        )
    key, has_value, value = pair.partition("=")
    if not key:
        raise SpecError(f"--toleration {text!r}: the key is empty")
    if has_value:
        return {"key": key, "operator": "Equal", "value": value, "effect": effect}
    return {"key": key, "operator": "Exists", "effect": effect}


def image_tag(image):
    """The tag of an image reference, or None. A digest or a registry port is not a tag."""
    name = image.split("@", 1)[0]
    last = name.rsplit("/", 1)[-1]
    return last.rsplit(":", 1)[1] if ":" in last else None


def parse_port(value, flag):
    try:
        port = int(value)
    except (TypeError, ValueError):
        raise SpecError(f"{flag} {value!r}: expected a port number") from None
    if not 1 <= port <= 65535:
        raise SpecError(f"{flag} {port}: expected a port from 1 to 65535")
    return port


class RunSpec:
    """Validated generate options. Holds no cluster state; ClusterFacts does."""

    def __init__(
        self,
        suite,
        config,
        nodes,
        image,
        namespace,
        workspace,
        node_selector=None,
        tolerations=None,
        image_pull_secret=None,
        ttl=DEFAULT_TTL,
        agent_port=DEFAULT_AGENT_PORT,
        node_wait=DEFAULT_NODE_WAIT,
    ):
        if not namespace:
            raise SpecError("--namespace is required; generate never uses the kubeconfig context's namespace")
        if not image:
            raise SpecError("--image is required")
        if not isinstance(config, dict):
            raise SpecError("--config_file must hold a JSON object")
        try:
            count = int(nodes)
        except (TypeError, ValueError):
            raise SpecError(f"--nodes {nodes!r}: expected a whole number") from None
        if count < 1:
            raise SpecError(f"--nodes {count}: expected 1 or more")
        self.suite = suite
        self.config = config
        self.nodes = count
        self.image = image
        self.namespace = namespace
        self.workspace = parse_workspace(workspace)
        self.node_selector = dict(node_selector or {})
        self.tolerations = list(tolerations or [])
        self.image_pull_secret = image_pull_secret
        self.ttl_seconds = parse_duration(ttl, "--ttl", allow_infinity=True)
        self.agent_port = parse_port(agent_port, "--agent-port")
        self.node_wait_seconds = parse_duration(node_wait, "--node-wait")
