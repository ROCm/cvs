'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import os
import posixpath
import re
from fnmatch import fnmatchcase
from itertools import product

import yaml

from cvs.core.feature.status import STATUSES, UNSUPPORTED, enabled_switches, needed_switches

DEFAULTS_FILE = "_metadata_defaults.yaml"
SUITES_FILE = "_metadata.yaml"
SCHEMA_VERSION = 1
SUITE_STATUSES = (*STATUSES, UNSUPPORTED)
KINDS = ("platforms", "schedulers")
SKIP_DIRS = {"resources", "unittests", "__pycache__"}
PLATFORM_PATTERN = re.compile(r"mi([0-9x]{3})x?")
# What a suite needs from the node it runs on; cvs k8s-job shapes its pods from these.
# nics: the suite tests the RDMA NICs on every node.
NEEDS = {"gpus": True, "nics": False}


class MetadataError(ValueError):
    """A metadata file breaks a load rule; the message names the file."""


def expand(pattern, known):
    """Known platforms matched by ``pattern``.

    An x in a digit position matches any digit, on either side: the family mi4xx
    matches mi450x, and the known name mi45xx, which stands for MI450X and MI455X,
    matches mi4xx and mi455x.
    """
    m = PLATFORM_PATTERN.fullmatch(str(pattern))
    if not m:
        return []
    found = []
    for name in known:
        n = PLATFORM_PATTERN.fullmatch(name)
        if n and all(a == b or "x" in (a, b) for a, b in zip(m.group(1), n.group(1))):
            found.append(name)
    return found


def _read(path):
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        raise MetadataError(f"{path}: cannot read: {e}") from None
    if not isinstance(data, dict):
        raise MetadataError(f"{path}: expected a mapping at the top level")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise MetadataError(f"{path}: schema_version must be {SCHEMA_VERSION}")
    return data


def _check_keys(path, where, data, allowed):
    if not isinstance(data, dict):
        raise MetadataError(f"{path}: {where} must be a mapping")
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise MetadataError(f"{path}: {where}: unknown key(s) {', '.join(unknown)}; allowed: {', '.join(allowed)}")


def _statuses(path, where, data, known):
    """Validate a name -> status mapping and tag each status with its source file."""
    data = data or {}
    if not isinstance(data, dict):
        raise MetadataError(f"{path}: {where} must map names to statuses")
    for name, status in data.items():
        if known is not None and name not in known:
            raise MetadataError(f"{path}: {where}: unknown name {name!r}; known: {', '.join(known)}")
        if status not in SUITE_STATUSES:
            raise MetadataError(
                f"{path}: {where}.{name}: unknown status {status!r}; expected one of: {', '.join(SUITE_STATUSES)}"
            )
    return {name: (status, path) for name, status in data.items()}


def _needs(path, where, data):
    data = data or {}
    _check_keys(path, where, data, NEEDS)
    for key, value in data.items():
        if not isinstance(value, bool):
            raise MetadataError(f"{path}: {where}.{key}: invalid value {value!r}")
    return {**NEEDS, **data}


class _MetadataLoader:
    """Reads the metadata files of one CVS install; see SuiteMetadata.load."""

    def __init__(self, tests_dirs, config_dirs, suites):
        self.tests_dirs = [os.path.normpath(d) for d in tests_dirs]
        self.config_dirs = config_dirs
        self.suites = suites
        self.core = self.tests_dirs[0]
        self.by_dir = {}
        for name, directory in suites.items():
            self.by_dir.setdefault(os.path.normpath(directory), []).append(name)
        self.known = {}
        self.defaults = {}
        self.entries = {}
        self.needs = {}
        self.configs = []
        self._config_files = None

    def run(self):
        self._read_root()
        for tests_dir in self.tests_dirs:
            for dirpath, dirs, files in os.walk(tests_dir):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                here = os.path.normpath(dirpath)
                if DEFAULTS_FILE in files and here != self.core:
                    self._read_defaults(os.path.join(dirpath, DEFAULTS_FILE), here)
                if SUITES_FILE in files:
                    self._read_suites(os.path.join(dirpath, SUITES_FILE), here)
        parts = {name: self._resolve(name, os.path.normpath(directory)) for name, directory in self.suites.items()}
        folders = {name: self._folder(os.path.normpath(directory)) for name, directory in self.suites.items()}
        needs = {name: self.needs.get(name, dict(NEEDS)) for name in self.suites}
        return SuiteMetadata(self.known["platforms"], self.known["schedulers"], parts, self.configs, folders, needs)

    def _read_root(self):
        path = os.path.join(self.core, DEFAULTS_FILE)
        if not os.path.isfile(path):
            raise MetadataError(f"{path}: missing; it lists the known platforms and schedulers")
        data = _read(path)
        _check_keys(path, "top level", data, ("schema_version", *KINDS))
        self.defaults[self.core] = {}
        for kind in KINDS:
            if not data.get(kind):
                raise MetadataError(f"{path}: {kind} is required")
            self.defaults[self.core][kind] = _statuses(path, kind, data[kind], None)
            self.known[kind] = list(self.defaults[self.core][kind])

    def _read_defaults(self, path, here):
        data = _read(path)
        _check_keys(path, "top level", data, ("schema_version", *KINDS))
        self.defaults[here] = {kind: _statuses(path, kind, data.get(kind), self.known[kind]) for kind in KINDS}

    def _read_suites(self, path, here):
        data = _read(path)
        _check_keys(path, "top level", data, ("schema_version", "suites"))
        suites = data.get("suites") or {}
        if not isinstance(suites, dict):
            raise MetadataError(f"{path}: suites must be a mapping")
        local_suites = self.by_dir.get(here, [])
        for suite, entry in suites.items():
            if suite not in local_suites:
                raise MetadataError(
                    f"{path}: suites: {suite!r} is not a suite in this directory; "
                    f"suites here: {', '.join(sorted(local_suites)) or 'none'}"
                )
            entry = entry or {}
            _check_keys(path, f"suites.{suite}", entry, ("platforms", "schedulers", "configs", "needs"))
            self.entries[suite] = {
                kind: _statuses(path, f"suites.{suite}.{kind}", entry.get(kind), self.known[kind]) for kind in KINDS
            }
            self.needs[suite] = _needs(path, f"suites.{suite}.needs", entry.get("needs"))
            listed = entry.get("configs") or {}
            if not isinstance(listed, dict):
                raise MetadataError(
                    f"{path}: suites.{suite}.configs must map config paths or patterns to their platforms"
                )
            for config, spec in listed.items():
                self._read_config(path, suite, config, spec)

    def _read_config(self, path, suite, config, spec):
        where = f"suites.{suite}.configs.{config}"
        spec = {} if spec is None else spec
        _check_keys(path, where, spec, ("platforms",))
        matched = None
        if "platforms" in spec:
            patterns = spec["platforms"]
            if not isinstance(patterns, list) or not patterns:
                raise MetadataError(f"{path}: {where}.platforms must be a non-empty list")
            matched = []
            for pattern in patterns:
                names = expand(pattern, self.known["platforms"])
                if not names:
                    raise MetadataError(f"{path}: {where}: platform pattern {pattern!r} matches no known platform")
                matched += [name for name in names if name not in matched]
        if not any(fnmatchcase(name, config) for name in self._all_config_files()):
            raise MetadataError(f"{path}: {where}: no such config under {', '.join(self.config_dirs)}")
        self.configs.append({"pattern": config, "suite": suite, "platforms": matched, "source": path})

    def _all_config_files(self):
        if self._config_files is None:
            self._config_files = [
                os.path.relpath(os.path.join(dirpath, name), d).replace(os.sep, "/")
                for d in self.config_dirs
                for dirpath, _, files in os.walk(d)
                for name in files
            ]
        return self._config_files

    def _owner(self, directory):
        owner = max(
            (t for t in self.tests_dirs if directory == t or directory.startswith(t + os.sep)),
            key=len,
            default=None,
        )
        if owner is None:
            raise MetadataError(f"{directory}: not under any tests directory")
        return owner

    def _folder(self, directory):
        """The suite's directory relative to its tests directory, "/"-separated; "" at the top."""
        relative = os.path.relpath(directory, self._owner(directory))
        return "" if relative == "." else relative.replace(os.sep, "/")

    def _chain(self, directory):
        """Directories whose _metadata_defaults.yaml apply to a suite in ``directory``, nearest first."""
        owner = self._owner(directory)
        chain = [directory]
        while chain[-1] != owner:
            chain.append(os.path.dirname(chain[-1]))
        if owner != self.core:
            chain.append(self.core)
        return chain

    def _resolve(self, name, directory):
        layers = [self.entries.get(name, {})] + [self.defaults.get(d, {}) for d in self._chain(directory)]
        return {
            kind: {n: next(layer[kind][n] for layer in layers if n in layer.get(kind, {})) for n in self.known[kind]}
            for kind in KINDS
        }


class SuiteMetadata:
    """Resolved statuses for every suite, and the sample configs the metadata lists.

    ``configs`` is a list of {"pattern", "suite", "platforms" (None: from the file name), "source"}.
    """

    def __init__(self, platforms, schedulers, parts, configs, folders, needs=None):
        self.platforms = platforms
        self.schedulers = schedulers
        self._parts = parts
        self.configs = configs
        self._folders = folders
        self._needs = needs or {}

    @classmethod
    def load(cls, tests_dirs, config_dirs, suites):
        """Read every metadata file under ``tests_dirs`` and resolve each suite's statuses.

        Args:
            tests_dirs: cvs/tests first, whose _metadata_defaults.yaml is required,
                then the extension packages' tests directories.
            config_dirs: directories a listed config path or pattern must match a file under.
            suites: suite name -> directory that holds the suite's module.

        Raises:
            MetadataError: A file breaks a load rule.
        """
        return _MetadataLoader(tests_dirs, config_dirs, suites).run()

    def resolve(self, suite):
        """{"platforms": {name: (status, source_file)}, "schedulers": {...}} for ``suite``."""
        return {kind: dict(self._parts[suite][kind]) for kind in KINDS}

    def needs(self, suite):
        """The NEEDS of ``suite``, with its _metadata.yaml needs block applied; KeyError for an unknown suite."""
        return dict(self._needs[suite])

    def status(self, suite, platform, scheduler):
        """(platform_status, scheduler_status) for ``suite`` on one platform and scheduler."""
        parts = self._parts[suite]
        (p,) = self._names("platforms", platform)
        (s,) = self._names("schedulers", scheduler)
        return parts["platforms"][p][0], parts["schedulers"][s][0]

    def platform_name(self, value):
        """The known platform ``value`` stands for, or ``value`` itself when it matches none or several.

        For example, mi300 gives mi300x; mi35x matches both mi350x and mi355x, so it stays mi35x.
        """
        names = expand(value, self.platforms)
        return names[0] if len(names) == 1 else value

    def _names(self, kind, value):
        known = getattr(self, kind)
        if value is None:
            return known
        if value not in known:
            raise ValueError(f"unknown {kind[:-1]} {value!r}; known: {', '.join(known)}")
        return [value]

    def _combos(self, suite, platform, scheduler):
        parts = self._parts[suite]
        for p, s in product(self._names("platforms", platform), self._names("schedulers", scheduler)):
            yield p, s, needed_switches((parts["platforms"][p][0], parts["schedulers"][s][0]))

    def allowed_parts(self, suite, platform=None, scheduler=None):
        """The platforms and schedulers of ``suite`` in a combination allowed under the current switches.

        Returns two dicts, name -> (status, source_file), in known-name order.
        """
        enabled = enabled_switches()
        allowed = [
            (p, s)
            for p, s, needed in self._combos(suite, platform, scheduler)
            if needed is not None and needed <= enabled
        ]
        parts = self._parts[suite]
        return tuple(
            {n: parts[kind][n] for n in getattr(self, kind) if any(pair[i] == n for pair in allowed)}
            for i, kind in enumerate(KINDS)
        )

    def allowed(self, suite, platform=None, scheduler=None):
        """True when some combination under the filters is allowed under the current switches."""
        return bool(self.allowed_parts(suite, platform, scheduler)[0])

    def visible_suites(self, platform=None, scheduler=None):
        """(visible, hidden): suites allowed under the filters, and suite -> switches that would show it."""
        enabled = enabled_switches()
        visible, hidden = [], {}
        for suite in sorted(self._parts):
            options = [
                needed - enabled for _, _, needed in self._combos(suite, platform, scheduler) if needed is not None
            ]
            if any(not missing for missing in options):
                visible.append(suite)
            elif options:
                hidden[suite] = sorted(min(options, key=lambda missing: (len(missing), sorted(missing))))
        return visible, hidden

    def folder_suites(self, config):
        """Suites whose tests folder is the config's folder, under it, or above it.

        Sample configs mirror cvs/tests (config_file/rccl/ serves cvs/tests/rccl/), and
        suites in a subfolder such as health/install share their parent's configs.
        """
        folder = posixpath.dirname(config)
        if not folder:
            return []
        return [
            suite
            for suite, own in sorted(self._folders.items())
            if own and (own == folder or own.startswith(folder + "/") or folder.startswith(own + "/"))
        ]

    def name_platforms(self, config):
        """Known platforms a config's file name prefix names (mi300x_, mi35x_, mi3xx_), or None without one."""
        prefix = posixpath.basename(config).split("_", 1)[0]
        if not PLATFORM_PATTERN.fullmatch(prefix):
            return None
        return expand(prefix, self.platforms)

    def config_owner(self, config):
        """(suites, platforms) that ``config`` serves.

        A config that metadata lists, by path or fnmatch pattern (``*`` also matches
        ``/``), serves each listing suite, on the listed platforms or, without them,
        on its name_platforms(). Any other config serves its folder_suites() on its
        name_platforms(). A name with no GPU prefix means every platform.
        """
        named = self.name_platforms(config)
        default = list(self.platforms) if named is None else named
        entries = [entry for entry in self.configs if fnmatchcase(config, entry["pattern"])]
        if not entries:
            return self.folder_suites(config), default
        served = set()
        for entry in entries:
            served.update(default if entry["platforms"] is None else entry["platforms"])
        return sorted({entry["suite"] for entry in entries}), [p for p in self.platforms if p in served]

    def suite_configs(self, all_configs, suite=None, platform=None):
        """The configs from ``all_configs`` that match the filters, in their given order.

        A config is kept when its config_owner() platforms include ``platform`` and one of
        its suites (``suite``, if given) is allowed there. A config that serves no suite
        is kept unless ``suite`` is given.
        """
        if suite is not None and suite not in self._parts:
            raise ValueError(f"unknown suite {suite!r}")
        self._names("platforms", platform)
        kept = []
        for config in all_configs:
            suites, platforms = self.config_owner(config)
            if platform is not None and platform not in platforms:
                continue
            if suite is not None:
                suites = [owner for owner in suites if owner == suite]
            elif not suites:
                kept.append(config)
                continue
            if any(self.allowed(owner, platform=platform) for owner in suites):
                kept.append(config)
        return kept
