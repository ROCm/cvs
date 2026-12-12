import json
import os
import posixpath
import shutil

from cvs.core.feature.suite_metadata import PLATFORM_PATTERN, expand
from cvs.extension import ExtensionConfig

from .base import cli_status_enabled

CONFIG_EXTENSIONS = (".json", ".yaml", ".sh")
KNOWN_ROOT_NAMES = ("config_file", "cluster_file", "env_file", "acceptance_manifest")
# A root used only by a beta or preview command is shown only when that command is.
ROOT_STATUSES = {"acceptance_manifest": "preview"}


def shown_root_names():
    """The KNOWN_ROOT_NAMES shown under the current CVS_BETA and CVS_PREVIEW switches."""
    return tuple(name for name in KNOWN_ROOT_NAMES if cli_status_enabled(ROOT_STATUSES.get(name, "supported")))


def is_config_file(filename):
    return filename.endswith(CONFIG_EXTENSIONS)


def is_threshold_file(config):
    return config.endswith("threshold.json")


def read_config(root, config):
    """The JSON object in ``config`` under ``root``, or {} when it is not one."""
    try:
        with open(os.path.join(root, config)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def named_threshold(root, config):
    """The ``threshold_json`` value of ``config`` under ``root``, or "" when it names none."""
    value = read_config(root, config).get("threshold_json")
    return value.strip() if isinstance(value, str) else ""


def threshold_path(root, config):
    """Root-relative path of the shipped threshold file ``config`` names, or "" when there is none."""
    return shipped_path(root, config, named_threshold(root, config))


def shipped_path(root, config, value):
    """Root-relative path of the shipped file a threshold_json ``value`` of ``config`` names, or "" when there is none."""
    # A placeholder may follow the file name: "mi325x_x_threshold.json <changeme>".
    words = value.split()
    if not words:
        return ""
    path = posixpath.normpath(posixpath.join(posixpath.dirname(config), words[0]))
    return path if os.path.isfile(os.path.join(root, path)) else ""


def platform_threshold(root, config, platform, platforms):
    """The threshold file ``config`` would use on ``platform``, written as threshold_json is.

    Siblings of the threshold file ``config`` names differ from it only in the GPU prefix,
    as mi300x_x_threshold.json is to mi325x_x_threshold.json. The result is the sibling
    for ``platform``; without one, the nearest platform's sibling followed by <changeme>,
    since its values were measured on another GPU. The named value is returned unchanged
    when the threshold file has no GPU prefix, since it then serves every platform, and
    when ``config`` names no shipped threshold file.

    Args:
        platform: a name in ``platforms``, the known platform names.
    """
    named = named_threshold(root, config)
    path = threshold_path(root, config)
    if not path:
        return named
    folder, name = posixpath.split(path)
    prefix, _, rest = name.partition("_")
    if not rest or not PLATFORM_PATTERN.fullmatch(prefix):
        return named
    by_platform = {}
    siblings = [entry.partition("_") for entry in os.listdir(os.path.join(root, folder))]
    # A sibling for one GPU wins over a family one such as mi3xx_.
    for sibling_prefix, _, sibling_rest in sorted(siblings, key=lambda parts: parts[0].count("x")):
        if sibling_rest == rest and PLATFORM_PATTERN.fullmatch(sibling_prefix):
            for covered in expand(sibling_prefix, platforms):
                by_platform.setdefault(covered, f"{sibling_prefix}_{rest}")
    if not by_platform:
        return named
    written_folder = posixpath.dirname(named.split()[0])
    if platform in by_platform:
        return posixpath.join(written_folder, by_platform[platform])
    nearest = min(by_platform, key=lambda other: _platform_distance(platform, other))
    return f"{posixpath.join(written_folder, by_platform[nearest])} <changeme>"


def _platform_distance(platform, other):
    """Sort key putting the platforms nearest ``platform`` first: same family, then closest number, then newer."""
    code, other_code = PLATFORM_PATTERN.fullmatch(platform).group(1), PLATFORM_PATTERN.fullmatch(other).group(1)
    shared = next((i for i, (a, b) in enumerate(zip(code, other_code)) if a != b), len(code))
    number, other_number = int(code.replace("x", "0")), int(other_code.replace("x", "0"))
    return -shared, abs(number - other_number), -other_number


def find_config_roots():
    """
    Find config directories from cvs and extension packages.

    Searches core cvs input dirs first, then extension packages via extension.ini.
    """
    plugin_dir = os.path.dirname(__file__)
    cvs_dir = os.path.dirname(plugin_dir)
    roots = []

    names = shown_root_names()
    for name in names:
        root = os.path.join(cvs_dir, "input", name)
        if os.path.exists(root):
            roots.append(root)

    config = ExtensionConfig()
    for input_dir in config.get_input_dirs():
        for name in names:
            root = os.path.join(input_dir, name)
            if os.path.exists(root):
                roots.append(root)

    return roots


def root_name(root_path):
    return os.path.basename(root_path)


def parse_scope(path):
    """
    Parse optional root prefix from a user path.

    Returns (root_filter, subpath) where root_filter is None or one of shown_root_names().
    """
    normalized = (path or "").strip("/")
    if not normalized:
        return None, ""

    parts = normalized.split("/", 1)
    if parts[0] in shown_root_names():
        return parts[0], parts[1] if len(parts) > 1 else ""
    return None, normalized


def filter_roots(roots, root_filter):
    if root_filter is None:
        return roots
    return [root for root in roots if root_name(root) == root_filter]


def list_config_files(root, subpath):
    base = os.path.join(root, subpath) if subpath else root
    if not os.path.exists(base):
        return []

    result = []
    for dirpath, _dirs, files in os.walk(base):
        for filename in files:
            if is_config_file(filename):
                rel = os.path.relpath(os.path.join(dirpath, filename), root)
                result.append(rel)
    return sorted(result)


def find_config_file(roots, subpath):
    for root in roots:
        candidate = os.path.join(root, subpath)
        if os.path.isfile(candidate):
            return candidate
    return None


def group_files_by_dir(files):
    grouped = {}
    for filepath in files:
        parent = os.path.dirname(filepath)
        grouped.setdefault(parent, []).append(filepath)
    for parent in grouped:
        grouped[parent] = sorted(grouped[parent])
    return dict(sorted(grouped.items()))


def collect_dir_entries(files):
    """Return (dir_paths, root_level_files) relative to a config root."""
    dirs = set()
    root_files = []
    for filepath in files:
        parent = os.path.dirname(filepath)
        if not parent:
            root_files.append(filepath)
        else:
            dirs.add(parent)
    return sorted(dirs), sorted(root_files)


def group_dirs_by_first_segment(dir_paths):
    groups = {}
    for dir_path in dir_paths:
        first = dir_path.split("/", 1)[0]
        entry = f"{dir_path}/"
        groups.setdefault(first, []).append(entry)
    for first in groups:
        groups[first] = sorted(groups[first])
    return dict(sorted(groups.items()))


def copy_all_configs(roots, output_dir, force=False, select=None):
    """Copy every config under ``roots`` to ``output_dir/<root name>/``.

    ``select(root, configs)``, when given, returns the configs of ``root`` to copy.
    """
    if not output_dir:
        print("Error: --output required when using --all")
        return False

    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as exc:
        print(f"Error creating output directory {output_dir}: {exc}")
        return False

    copied_count = 0
    for root in roots:
        label = root_name(root)
        configs = list_config_files(root, "")
        if select:
            configs = select(root, configs)
        for config in configs:
            src = os.path.join(root, config)
            dest = os.path.join(output_dir, label, config)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if os.path.exists(dest) and not force:
                print(f"Error: File {dest} already exists. Use --force to overwrite.")
                return False
            try:
                shutil.copyfile(src, dest)
                copied_count += 1
            except OSError as exc:
                print(f"Error copying {src} to {dest}: {exc}")
                return False

    print(f"Copied {copied_count} config files to {output_dir}")
    return True


def copy_single_config(roots, subpath, output, force=False):
    if not subpath:
        print("Error: path to config file required for copying")
        return False

    config_file = find_config_file(roots, subpath)
    if not config_file:
        print(f"Config file not found: {subpath}")
        return False

    if os.path.isdir(output):
        dest = os.path.join(output, os.path.basename(config_file))
    else:
        dest = output

    dest_dir = os.path.dirname(dest)
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)

    if os.path.exists(dest) and not force:
        print(f"Error: File {dest} already exists. Use --force to overwrite.")
        return False

    try:
        shutil.copyfile(config_file, dest)
        print(f"Copied {config_file} to {dest}")
        return True
    except OSError as exc:
        print(f"Error copying {config_file} to {dest}: {exc}")
        return False


def print_flat_config_list(roots, subpath):
    found = False
    for root in roots:
        configs = list_config_files(root, subpath)
        if configs:
            display_path = os.path.join(root, subpath) if subpath else root
            print(f"Configs under {display_path}:")
            for config in configs:
                print(f"  {config}")
            found = True
    if not found:
        print("No config files found at the specified path.")
    return found
