#!/usr/bin/env bash
set -euo pipefail

fail() {
    if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
        echo "::error::$*"
    else
        echo "ERROR: $*" >&2
    fi
    exit 1
}

version="${1:-}"
ref="${2:-HEAD}"
notes_out="${3:-}"

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "VERSION '$version' is not X.Y.Z"
git rev-parse --verify "${ref}^{commit}" >/dev/null 2>&1 || fail "ref '$ref' does not exist"

file_version=$(git show "${ref}:version.txt" 2>/dev/null) || fail "version.txt missing at $ref"
[ "$file_version" = "$version" ] || fail "version.txt at $ref is '$file_version', expected '$version'"

[ -n "$(git branch -r --contains "$ref" --list 'origin/release/cvs-*')" ] \
    || fail "$ref is not on a release/cvs-* branch"

changelog=$(git show "${ref}:CHANGELOG.md" 2>/dev/null) || fail "CHANGELOG.md missing at $ref"
heading=$(grep -m1 -E "^## \[$version\] - " <<< "$changelog") \
    || fail "CHANGELOG.md at $ref has no [$version] section"
[[ "$heading" =~ \ -\ [0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] \
    || fail "set the release date in: $heading"

notes=$(awk -v h="$heading" '$0 == h {on = 1; next} on && /^## \[/ {exit} on' <<< "$changelog")
[ -n "$notes" ] || fail "CHANGELOG.md [$version] section is empty"

if [ -n "$notes_out" ]; then
    printf '%s\n' "$notes" > "$notes_out"
fi

echo "Release check passed for v$version at $ref"
