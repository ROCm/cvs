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

from cvs.k8s import suites

CONFIG_DIR = "/etc/cvs"
ENV_DIR = f"{CONFIG_DIR}/env"
SCRATCH_DIR = "/var/lib/cvs"
DEFAULT_WORKSPACE_TARGET = "/cvs/workspace"
DEFAULT_DATA_TARGET = "/cvs/data"
DEFAULT_AGENT_PORT = 8470
DEFAULT_NODE_WAIT = "30m"
DEFAULT_TTL = "60s"
INFINITY = "infinity"

_DURATION_UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))
_DURATION_RE = re.compile(r"^(\d+)([smhd])$")
_WORKSPACE_KINDS = ("pvc", "nfs", "hostpath")
_VOLUME_OPTIONS = ("export", "subpath", "target")
_RESERVED_TARGETS = (CONFIG_DIR, SCRATCH_DIR)
_TOLERATION_EFFECTS = ("NoSchedule", "PreferNoSchedule", "NoExecute")
HOST_PATHS = ("/sys", "/dev/kfd", "/dev/dri", "/etc/os-release", "/opt/rocm")
_ENV_SCRIPT_KEY = "env_source_script"
_FILE_NAME_RE = re.compile(r"^[-._a-zA-Z0-9]+$")
_RESOURCE_RE = re.compile(r"^[a-z0-9]([-a-z0-9.]*[a-z0-9])?/[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?$")
_LABEL_VALUE_RE = re.compile(r"^[A-Za-z0-9]([-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?$")

Workspace = namedtuple(
    "Workspace",
    ["kind", "value", "export", "target", "subpath", "readonly"],
    defaults=(DEFAULT_WORKSPACE_TARGET, None, False),
)
EnvScript = namedtuple("EnvScript", ["name", "content"])
EnvScript.__doc__ = "A local env_source_script shipped in the ConfigMap and mounted at ENV_DIR/<name>."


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


def _within(path, parent):
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def nfs_mount_source(path, flag):
    """Resolve a local NFS mount path to (server, export) with findmnt on the machine that runs generate."""
    hint = "give nfs=<server>,export=<path>"
    try:
        result = subprocess.run(
            ["findmnt", "-nP", "-o", "FSTYPE,SOURCE,TARGET", "-T", path], capture_output=True, text=True, check=False
        )
    except OSError as exc:
        raise SpecError(f"{flag} nfs={path}: cannot run findmnt ({exc.strerror}); {hint}") from None
    lines = result.stdout.splitlines()
    fields = dict(item.partition("=")[::2] for item in shlex.split(lines[0])) if lines else {}
    server, _, export = fields.get("SOURCE", "").partition(":/")
    if result.returncode != 0 or not fields.get("FSTYPE", "").startswith("nfs") or not server:
        raise SpecError(f"{flag} nfs={path}: not an NFS mount on this machine; {hint}")
    below = posixpath.relpath(path, fields["TARGET"])
    return server, posixpath.normpath(posixpath.join("/" + export, below))


def parse_volume(text, flag, default_target, allow_readonly=False):
    """Parse <type>=<value>[,export=<path>][,subpath=<dir>][,target=<path>], plus readonly when allowed.

    The type is pvc=<claim>, nfs=<server> with export=, nfs=<local NFS mount path>, or hostpath=<path>.
    """
    head, _, rest = str(text).partition(",")
    kind, sep, value = head.partition("=")
    if not sep or kind not in _WORKSPACE_KINDS or not value:
        raise SpecError(
            f"{flag} {text!r}: expected pvc=<claim>, nfs=<server>,export=<path>, nfs=<mount path> or hostpath=<path>"
        )
    options, readonly = {}, False
    for item in filter(None, rest.split(",")):
        if allow_readonly and item == "readonly":
            readonly = True
            continue
        key, sep, option = item.partition("=")
        if not sep or not option or key not in _VOLUME_OPTIONS:
            raise SpecError(f"{flag} {text!r}: unknown option {item!r}")
        options[key] = option
    export = options.get("export")
    if kind != "nfs" and export:
        raise SpecError(f"{flag} {text!r}: export= applies only to nfs")
    if kind == "nfs" and not export:
        if not value.startswith("/"):
            raise SpecError(f"{flag} {text!r}: nfs needs export=<path>, or the path of an NFS mount on this machine")
        value, export = nfs_mount_source(posixpath.normpath(value), flag)
    if kind in ("hostpath", "nfs") and not (export or value).startswith("/"):
        raise SpecError(f"{flag} {text!r}: the path must be absolute")
    subpath = options.get("subpath")
    if subpath and (subpath.startswith("/") or ".." in subpath.split("/")):
        raise SpecError(f"{flag} {text!r}: subpath must be a relative path without '..'")
    target = posixpath.normpath(options.get("target", default_target))
    if not target.startswith("/") or target == "/":
        raise SpecError(f"{flag} {text!r}: target must be an absolute path below /")
    if any(_within(target, r) or _within(r, target) for r in _RESERVED_TARGETS):
        raise SpecError(f"{flag} {text!r}: target {target} overlaps {' or '.join(_RESERVED_TARGETS)}, which CVS uses")
    return Workspace(kind, value, export, target, subpath, readonly)


def parse_workspace(text):
    return parse_volume(text, "--workspace", DEFAULT_WORKSPACE_TARGET)


def parse_data(text):
    return parse_volume(text, "--data", DEFAULT_DATA_TARGET, allow_readonly=True)


def with_shared_fs(config, path):
    """The config with paths.shared_fs set to path, so {shared_fs} is the same mount in every pod."""
    paths = config.get("paths")
    if not isinstance(paths, dict) or "shared_fs" not in paths:
        return config
    return dict(config, paths=dict(paths, shared_fs=path))


def ship_env_scripts(config):
    """Read every env_source_script on this machine; return (config pointing at ENV_DIR, [EnvScript])."""
    scripts = {}

    def ship(path):
        if path not in scripts:
            name = posixpath.basename(path)
            if not _FILE_NAME_RE.match(name) or any(s.name == name for s in scripts.values()):
                raise SpecError(f"{_ENV_SCRIPT_KEY} {path}: needs a unique file name of letters, digits, '-', '_', '.'")
            try:
                with open(path) as handle:
                    scripts[path] = EnvScript(name, handle.read())
            except OSError as exc:
                raise SpecError(
                    f"{_ENV_SCRIPT_KEY} {path}: {exc.strerror}; generate reads it on this machine"
                ) from None
        return f"{ENV_DIR}/{scripts[path].name}"

    def walk(node):
        if isinstance(node, dict):
            return {
                k: ship(v) if k == _ENV_SCRIPT_KEY and isinstance(v, str) and v else walk(v) for k, v in node.items()
            }
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    shipped = walk(config)
    return shipped, list(scripts.values())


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


def parse_host_paths(text):
    """Parse --host-paths: a comma-separated subset of HOST_PATHS, or 'none'."""
    if str(text).strip() == "none":
        return ()
    paths = tuple(posixpath.normpath(p.strip()) for p in str(text).split(",") if p.strip())
    unknown = [p for p in paths if p not in HOST_PATHS]
    if unknown or not paths:
        raise SpecError(f"--host-paths {text!r}: expected 'none' or some of {','.join(HOST_PATHS)}")
    return tuple(p for p in HOST_PATHS if p in paths)


def parse_resource_name(text, flag):
    """An extended resource name such as rdma/rdma_ionic or amd.com/nic."""
    if not _RESOURCE_RE.match(str(text)):
        raise SpecError(f"{flag} {text!r}: expected a resource name <domain>/<name>, such as amd.com/nic")
    return str(text)


def parse_label_value(text, flag):
    if not _LABEL_VALUE_RE.match(str(text)):
        raise SpecError(f"{flag} {text!r}: expected up to 63 letters, digits, '-', '_' or '.'")
    return str(text)


def _parse_count(nodes):
    try:
        count = int(nodes)
    except (TypeError, ValueError):
        raise SpecError(f"--nodes {nodes!r}: expected a whole number") from None
    if count < 1:
        raise SpecError(f"--nodes {count}: expected 1 or more")
    return count


def parse_nodelist(text):
    """Parse --nodelist n1,n2,... into a list of distinct node names, in the given order."""
    nodes = [n.strip() for n in str(text).split(",")]
    if not all(nodes):
        raise SpecError(f"--nodelist {text!r}: expected node names separated by commas")
    if len(set(nodes)) != len(nodes):
        raise SpecError(f"--nodelist {text!r}: a node is listed twice; the run places one pod per node")
    return nodes


def with_node_count(suite, config, count):
    """The config with the suite's node-count key set to count when it is missing or <changeme>.

    Raise SpecError when the config sets a different number. A config without the
    key's parent sections, or with a value that is not a number, is left as it is.
    """
    if not suite.node_count:
        return config
    *parents, leaf = suite.node_count
    sections = [config]
    for key in parents:
        section = sections[-1].get(key)
        if not isinstance(section, dict):
            return config
        sections.append(section)
    value = sections[-1].get(leaf)
    if value is not None and "<changeme>" not in str(value):
        try:
            configured = int(value)
        except (TypeError, ValueError):
            return config
        if configured != count:
            raise SpecError(
                f"the run has {count} nodes, but the config sets {'.'.join(suite.node_count)} to {configured}; "
                "make them match"
            )
        return config
    rebuilt = str(count)
    for section, key in zip(reversed(sections), reversed(suite.node_count)):
        rebuilt = dict(section, **{key: rebuilt})
    return rebuilt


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
        nodelist=None,
        data=None,
        host_paths=None,
        nic_count=None,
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
        if (nodes is None) == (nodelist is None):
            raise SpecError("give exactly one of --nodes and --nodelist")
        self.nodelist = parse_nodelist(nodelist) if nodelist is not None else None
        count = len(self.nodelist) if self.nodelist else _parse_count(nodes)
        suite_info = suites.lookup(suite)
        config = with_node_count(suite_info, config, count)
        if host_paths is not None and suite_info.profile != suites.HOST:
            raise SpecError(f"--host-paths applies only to host-check suites, not {suite!r}")
        self.host_paths = HOST_PATHS if host_paths is None else parse_host_paths(host_paths)
        if nic_count is not None and not suites.uses_nics(suite_info, count):
            raise SpecError(
                f"--nic-count applies only to runs that use the backend NICs, not {suite!r} on {count} nodes"
            )
        try:
            self.nic_count = int(nic_count) if nic_count is not None else 1
        except (TypeError, ValueError):
            raise SpecError(f"--nic-count {nic_count!r}: expected a whole number") from None
        if self.nic_count < 1:
            raise SpecError(f"--nic-count {self.nic_count}: expected 1 or more")
        self.workspace = parse_workspace(workspace)
        self.data = parse_data(data) if data else None
        if self.data and (
            _within(self.data.target, self.workspace.target) or _within(self.workspace.target, self.data.target)
        ):
            raise SpecError(f"--data target {self.data.target} overlaps the workspace at {self.workspace.target}")
        self.suite = suite
        self.config = with_shared_fs(config, (self.data or self.workspace).target)
        self.env_scripts = []
        self.nodes = count
        self.image = image
        self.namespace = namespace
        self.node_selector = dict(node_selector or {})
        self.tolerations = list(tolerations or [])
        self.image_pull_secret = image_pull_secret
        self.ttl_seconds = parse_duration(ttl, "--ttl", allow_infinity=True)
        self.agent_port = parse_port(agent_port, "--agent-port")
        self.node_wait_seconds = parse_duration(node_wait, "--node-wait")

    def ship_env_scripts(self):
        """Copy the config's env_source_script files into the run. Reads local files, so call it after validation."""
        self.config, self.env_scripts = ship_env_scripts(self.config)
