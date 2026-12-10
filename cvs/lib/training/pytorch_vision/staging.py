"""Stage a read-only dataset onto each node's local storage before training."""

import copy
import shlex

from cvs.lib.training.pytorch_common.suite import RUN_ID

_MARKER = ".cvs_staged"
_IN_PROGRESS = ".cvs_staging"

# A copy that ``remove_after_run`` will delete lives in a directory carrying the
# run id, so deleting it cannot pull the dataset out from under another run that
# is reading the same node at the same time.

# Runs on every host. The source is summarised as a manifest: every file's
# relative path, size and modification time, plus every directory name (an
# empty class directory changes the label set). The copy is verified against
# that manifest, and a later run reuses a copy whose marker holds the same
# manifest. File count and total bytes alone cannot see a file moved to another
# class or replaced by one of the same size. A destination without either
# marker is left alone, so a mistyped path cannot delete unrelated data.
#
# The manifest walks each second-level directory in parallel (ImageNet's class
# directories): one serial walk of ImageNet on the shared filesystem took 56 s
# per node. Each walk prints a single line so concurrent writes to the pipe
# cannot interleave mid-line, and the lines are sorted before they are hashed
# so completion order does not matter.
_SCRIPT = r"""
set -euo pipefail
src=$1; dst=$2; jobs=$3
walk_tree() {
    local lines digest stats link
    lines=$(find "$@" ! -name __MARKER__ ! -name __IN_PROGRESS__ \( -type f -printf 'f\t%p\t%s\t%T@\n' -o -type d -printf 'd\t%p\n' -o -type l -printf 'l\t%p\n' \) | LC_ALL=C sort)
    digest=$(printf '%s\n' "$lines" | sha256sum | cut -c1-64)
    stats=$(printf '%s\n' "$lines" | awk -F'\t' '$1 == "f" {n++; b += $3} END {printf "%d %d", n, b}')
    # A symlink is neither copied nor counted, so a link-backed tree would
    # verify against an equally incomplete copy.
    link=$(printf '%s\n' "$lines" | awk -F'\t' '$1 == "l" {print $2; exit}')
    printf '%s %s %s\n' "$stats" "$digest" "$link"
}
export -f walk_tree
# Prints "<files> <bytes> <manifest digest> [first symlink]". Paths are relative to the tree root, so a
# source and its copy produce the same digest when the copy preserved sizes and times.
summarise() {
    local walks
    cd "$1"
    walks=$({ walk_tree . -maxdepth 2
              find . -mindepth 2 -maxdepth 2 -type d -print0 | xargs -0 -r -P "$jobs" -n 1 bash -c 'walk_tree "$1" -mindepth 1' _
            } | LC_ALL=C sort)
    printf '%s\n' "$walks" | awk '{n += $1; b += $2} END {printf "%d %d ", n, b}'
    printf '%s ' "$(printf '%s\n' "$walks" | awk '{print $3}' | sha256sum | cut -c1-64)"
    printf '%s\n' "$(printf '%s\n' "$walks" | awk 'NF > 3 {sub(/^[^ ]+ [^ ]+ [^ ]+ /, ""); print; exit}')"
}
[ -d "$src" ] || { echo "staging source $src is not a directory"; exit 1; }
parent=$(dirname "$dst")
mkdir -p "$parent"
# The config check compares spellings; aliases such as symlinked parents only
# show on the host, so compare the resolved paths before anything is written.
real_src=$(realpath -e "$src")
real_dst=$(realpath -m "$dst")
case "$real_dst/" in "$real_src/"*) echo "staging destination $dst resolves to $real_dst, inside the source $real_src"; exit 1;; esac
case "$real_src/" in "$real_dst/"*) echo "staging source $src resolves to $real_src, inside the destination $real_dst"; exit 1;; esac
exec 9>"$parent/.$(basename "$dst").lock"
flock 9
# Only a directory can be a staged copy. A mistyped destination that names an
# ordinary file, or a link to anything, is never removed or replaced.
if [ -L "$dst" ] || { [ -e "$dst" ] && [ ! -d "$dst" ]; }; then
    echo "refusing to use $dst: it exists and is not a directory (a file or a link), so it was not created by CVS dataset staging"
    exit 1
fi
read -r count bytes digest link < <(summarise "$src")
if [ -n "$link" ]; then
    echo "staging source contains a symbolic link: $link; staging copies regular files only, so replace links with the files they point to"
    exit 1
fi
signature="$src $count $bytes $digest"
if [ -f "$dst/__MARKER__" ] && [ "$(cat "$dst/__MARKER__")" = "$signature" ]; then
    # The marker only says what was copied. Compare what is on disk now with it, so
    # a file or class that vanished from the cache is not reported as verified.
    read -r have_count have_bytes have_digest _ < <(summarise "$dst")
    if [ "$have_count $have_bytes $have_digest" != "$count $bytes $digest" ]; then
        echo "refusing to reuse $dst: its files no longer match the manifest saved when it was staged ($have_count files, $have_bytes bytes, manifest $have_digest; expected $count, $bytes, $digest); another run may still be reading it, so it is left in place; remove it or choose another destination"
        exit 1
    fi
    echo "CVS_STAGE reused $count files, $bytes bytes at $dst"
    exit 0
fi
if [ -d "$dst" ] && [ -n "$(ls -A "$dst")" ] && [ ! -e "$dst/__MARKER__" ] && [ ! -e "$dst/__IN_PROGRESS__" ]; then
    echo "refusing to replace $dst: it was not created by CVS dataset staging"
    exit 1
fi
# A completed copy that no longer matches the source may still be mounted by
# another run, and deleting it would pull the dataset out from under that run.
if [ -e "$dst/__MARKER__" ]; then
    echo "refusing to replace $dst: its manifest differs from the source and another run may still be reading it; remove it or choose another destination"
    exit 1
fi
held=0
[ -d "$dst" ] && held=$(du -sb "$dst" | cut -f1)
avail=$(df -B1 --output=avail "$parent" | tail -1)
if [ $((avail + held)) -lt $((bytes + bytes / 20)) ]; then
    echo "staging needs $bytes bytes plus 5% headroom on $parent; $((avail + held)) available"
    exit 1
fi
rm -rf "$dst"
mkdir -p "$dst"
: > "$dst/__IN_PROGRESS__"
start=$(date +%s)
cd "$src"
find . -mindepth 1 -type d -printf '%P\0' | (cd "$dst" && xargs -0 -r mkdir -p)
find . -type f -printf '%P\0' | xargs -0 -r -P "$jobs" -n 1000 cp --parents -p -t "$dst"
read -r got_count got_bytes got_digest _ < <(summarise "$dst")
if [ "$got_count $got_bytes $got_digest" != "$count $bytes $digest" ]; then
    echo "staged copy does not match the source: $got_count files, $got_bytes bytes, manifest $got_digest; expected $count, $bytes, $digest"
    exit 1
fi
printf '%s' "$signature" > "$dst/__MARKER__"
rm -f "$dst/__IN_PROGRESS__"
echo "CVS_STAGE copied $count files, $bytes bytes to $dst in $(($(date +%s) - start))s"
""".replace("__MARKER__", _MARKER).replace("__IN_PROGRESS__", _IN_PROGRESS)


_REMOVE_SCRIPT = r"""
set -euo pipefail
dst=$1
[ -d "$dst" ] || exit 0
exec 9>"$(dirname "$dst")/.$(basename "$dst").lock"
flock 9
if [ -e "$dst/__MARKER__" ] || [ -e "$dst/__IN_PROGRESS__" ]; then
    rm -rf "$dst"
    echo "CVS_STAGE removed $dst"
else
    echo "CVS_STAGE kept $dst: it was not created by CVS dataset staging"
fi
""".replace("__MARKER__", _MARKER).replace("__IN_PROGRESS__", _IN_PROGRESS)


def effective_destination(staging, run_id=RUN_ID):
    """Where this run's copy lives.

    A copy that is removed after the run gets a directory of its own. A copy that
    is kept is shared by later runs, which reuse it only while its manifest still
    matches the source, so it keeps the configured path.
    """
    destination = staging.destination.rstrip("/")
    return f"{destination}-{run_id}" if staging.remove_after_run else destination


def remove_command(staging, run_id=RUN_ID):
    """Shell command that deletes a staged copy, and only a staged copy."""
    return (
        "bash -c " + shlex.quote(_REMOVE_SCRIPT) + " cvs-unstage " + shlex.quote(effective_destination(staging, run_id))
    )


def stage_command(staging, run_id=RUN_ID):
    """Shell command that stages ``staging.source`` into this run's destination."""
    args = (staging.source.rstrip("/"), effective_destination(staging, run_id), str(staging.parallel_copies))
    return "bash -c " + shlex.quote(_SCRIPT) + " cvs-stage " + " ".join(shlex.quote(arg) for arg in args)


def staged_container(container, staging, run_id=RUN_ID):
    """Container spec whose ``staging.source`` volume is mounted from the staged copy."""
    if not staging.enabled:
        return container
    staged = copy.deepcopy(container)
    args = staged.get("runtime", {}).get("args", {})
    source = staging.source.rstrip("/")
    destination = effective_destination(staging, run_id)
    volumes = []
    for volume in args.get("volumes") or []:
        host, sep, rest = str(volume).partition(":")
        if host.rstrip("/") != source:
            volumes.append(volume)
        elif staging.remove_after_run:
            # A disposable copy belongs to this run alone, so the configured mode applies.
            volumes.append(f"{destination}{sep}{rest}")
        else:
            # A kept copy is shared with later runs, and with any run still reading it.
            # Mount it read-only whatever the config says: a writable bind would let one
            # job change the copy another job is reading.
            container_path = rest.split(":", 1)[0]
            volumes.append(f"{destination}:{container_path}:ro")
    args["volumes"] = volumes
    return staged


def stage_dataset(host_handle, hosts, staging, run_id=RUN_ID):
    """Stage on every host and return each host's summary line."""
    return _run_on_hosts(host_handle, hosts, stage_command(staging, run_id), staging.timeout_s, "dataset staging")


def remove_staged_dataset(host_handle, hosts, staging, run_id=RUN_ID):
    """Delete the staged copy on every host and return each host's summary line."""
    return _run_on_hosts(
        host_handle, hosts, remove_command(staging, run_id), staging.timeout_s, "staged dataset removal"
    )


def _run_on_hosts(host_handle, hosts, command, timeout_s, action):
    result = host_handle.exec(
        command,
        timeout=timeout_s,
        detailed=True,
        print_console=False,
    )
    result = result or {}
    missing = sorted(set(hosts) - set(result))
    failures = {}
    summaries = {}
    for host, host_result in result.items():
        if isinstance(host_result, dict):
            output = host_result.get("output") or host_result.get("stdout") or ""
            exit_code = host_result.get("exit_code", 1)
        else:
            output, exit_code = str(host_result or ""), 1
        if exit_code != 0:
            failures[host] = output[-1500:]
            continue
        summaries[host] = next(
            (line for line in reversed(output.splitlines()) if line.startswith("CVS_STAGE ")),
            output.strip()[-300:],
        )
    if missing or failures:
        raise RuntimeError(f"{action} failed: missing={missing}, failures={failures}")
    return summaries
