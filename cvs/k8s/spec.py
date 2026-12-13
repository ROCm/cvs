'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import posixpath
import re
import shlex
import subprocess
from collections import namedtuple

DEFAULT_WORKSPACE_TARGET = "/cvs/workspace"
DEFAULT_DATA_TARGET = "/cvs/data"
DEFAULT_AGENT_PORT = 8470
DEFAULT_NODE_WAIT = "30m"
DEFAULT_TTL = "60s"
INFINITY = "infinity"

_DURATION_UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
_DURATION_RE = re.compile(r"^(\d+)([smhd])$")
_WORKSPACE_KINDS = ("pvc", "nfs", "hostpath")
_TOLERATION_EFFECTS = ("NoSchedule", "PreferNoSchedule", "NoExecute")
HOST_PATHS = ("/sys", "/dev/kfd", "/dev/dri", "/etc/os-release", "/opt/rocm")

Volume = namedtuple("Volume", ["kind", "value", "export", "target", "subpath", "readonly"])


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


def nfs_mount_source(path, flag):
    """(server, export) of the NFS mount that holds ``path`` on the machine that runs generate, from findmnt."""
    hint = f"{flag} nfs={path}: not an NFS mount on this machine; give nfs=<server>,export=<path>"
    try:
        result = subprocess.run(
            ["findmnt", "-nP", "-o", "FSTYPE,SOURCE,TARGET", "-T", path], capture_output=True, text=True
        )
    except OSError:
        raise SpecError(hint) from None
    lines = result.stdout.splitlines()
    fields = dict(item.partition("=")[::2] for item in shlex.split(lines[0])) if lines else {}
    server, _, export = fields.get("SOURCE", "").partition(":/")
    if not fields.get("FSTYPE", "").startswith("nfs") or not server:
        raise SpecError(hint)
    return server, posixpath.normpath(posixpath.join("/" + export, posixpath.relpath(path, fields["TARGET"])))


def parse_volume(text, flag, target, allow_readonly=False):
    """Parse <type>=<value>[,export=<path>][,subpath=<dir>][,target=<path>], plus readonly when allowed.

    The type is pvc=<claim>, nfs=<server> with export=, nfs=<local NFS mount path>, or hostpath=<path>.
    """
    head, *items = str(text).split(",")
    kind, _, value = head.partition("=")
    options = dict(item.partition("=")[::2] for item in items)
    allowed = {"export", "subpath", "target"} | ({"readonly"} if allow_readonly else set())
    if (
        kind not in _WORKSPACE_KINDS
        or not value
        or not set(options) <= allowed
        or options.pop("readonly", "")
        or not all(options.values())
        or (kind != "nfs" and "export" in options)
    ):
        readonly = "[,readonly]" if allow_readonly else ""
        raise SpecError(
            f"{flag} {text!r}: expected <type>=<value>[,export=<path>][,subpath=<dir>][,target=<path>]{readonly}, "
            "type pvc, nfs or hostpath"
        )
    export = options.get("export")
    if kind == "nfs" and not export:
        if not value.startswith("/"):
            raise SpecError(f"{flag} {text!r}: nfs needs export=<path>, or the path of an NFS mount on this machine")
        value, export = nfs_mount_source(value, flag)
    if kind != "pvc" and not (export or value).startswith("/"):
        raise SpecError(f"{flag} {text!r}: the path must be absolute")
    return Volume(kind, value, export, options.get("target", target), options.get("subpath"), "readonly" in items)


def with_shared_fs(config, path):
    """The config with paths.shared_fs set to ``path``, so {shared_fs} is the same mount in every pod."""
    paths = config.get("paths")
    if not isinstance(paths, dict) or "shared_fs" not in paths:
        return config
    return dict(config, paths=dict(paths, shared_fs=path))


def parse_nodelist(text):
    """Parse --nodelist n1,n2,... into a list of distinct node names, in the given order."""
    nodes = [n.strip() for n in str(text).split(",")]
    if not all(nodes):
        raise SpecError(f"--nodelist {text!r}: expected node names separated by commas")
    if len(set(nodes)) != len(nodes):
        raise SpecError(f"--nodelist {text!r}: a node is listed twice; the run places one pod per node")
    return nodes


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


def parse_host_paths(text):
    """Parse --host-paths: a comma-separated subset of HOST_PATHS, or 'none'."""
    if str(text).strip() == "none":
        return ()
    paths = {posixpath.normpath(p.strip()) for p in str(text).split(",")}
    if not paths <= set(HOST_PATHS):
        raise SpecError(f"--host-paths {text!r}: expected 'none' or some of {','.join(HOST_PATHS)}")
    return tuple(p for p in HOST_PATHS if p in paths)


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
        data=None,
        nodelist=None,
        host_paths=None,
        nic_count=1,
        node_selector=None,
        tolerations=None,
        image_pull_secret=None,
        ttl=DEFAULT_TTL,
        agent_port=DEFAULT_AGENT_PORT,
        node_wait=DEFAULT_NODE_WAIT,
        switches=(),
    ):
        if not namespace:
            raise SpecError("--namespace is required; generate never uses the kubeconfig context's namespace")
        if not image:
            raise SpecError("--image is required")
        if not isinstance(config, dict):
            raise SpecError("--config_file must hold a JSON object")
        self.nodelist = parse_nodelist(nodelist) if nodelist else None
        if nic_count < 1:
            raise SpecError(f"--nic-count {nic_count}: expected 1 or more")
        self.nic_count = nic_count
        self.host_paths = HOST_PATHS if host_paths is None else parse_host_paths(host_paths)
        try:
            count = len(self.nodelist) if self.nodelist else int(nodes)
        except (TypeError, ValueError):
            raise SpecError(f"--nodes {nodes!r}: expected a whole number") from None
        if count < 1:
            raise SpecError(f"--nodes {count}: expected 1 or more")
        self.suite = suite
        self.nodes = count
        self.image = image
        self.namespace = namespace
        self.workspace = parse_volume(workspace, "--workspace", DEFAULT_WORKSPACE_TARGET)
        self.data = parse_volume(data, "--data", DEFAULT_DATA_TARGET, allow_readonly=True) if data else None
        self.config = with_shared_fs(config, (self.data or self.workspace).target)
        self.node_selector = dict(node_selector or {})
        self.tolerations = list(tolerations or [])
        self.image_pull_secret = image_pull_secret
        self.ttl_seconds = parse_duration(ttl, "--ttl", allow_infinity=True)
        self.agent_port = parse_port(agent_port, "--agent-port")
        self.node_wait_seconds = parse_duration(node_wait, "--node-wait")
        self.node_wait = str(node_wait).strip()
        self.switches = list(switches)
