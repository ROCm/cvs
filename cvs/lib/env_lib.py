"""
env_lib.py

Utilities for safely constructing shell-compatible environment variable
exports, with controlled support for self-referential expansion (e.g. PATH).

Key guarantees:
- Prevents shell injection by quoting all user-provided values, AND by skipping
  entries whose NAME is not a legal environment variable name. A name cannot be
  quoted -- `export <name>=value` needs it bare -- so an illegal one would run
  as shell syntax rather than being assigned.
- Allows controlled expansion ONLY for `$KEY` where KEY is the variable being
  assigned (e.g., PATH=/x:$PATH, LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/y).
- Expansion is performed on the *remote shell*, not locally.

Also provides redact_secrets() for masking credential values in command
strings before they are logged.
"""

import re
import shlex

from cvs.lib import globals

log = globals.log

REDACTED = "<redacted>"

# Name words (split on "_", case-insensitive) that mark a secret: HF_TOKEN,
# SWITCH_SSH_PASSWORD, WANDB_API_KEY. Whole words only, so MAX_NUM_BATCHED_TOKENS
# and TOKENIZERS_PARALLELISM do not match.
_SECRET_WORDS = {"TOKEN", "PASSWORD", "PASSWD", "SECRET", "APIKEY"}
# A last word naming a location means the value is not the secret (HF_TOKEN_PATH, password_file).
_LOCATION_WORDS = {"FILE", "PATH", "DIR"}

_ASSIGNMENT = re.compile(r"(?<![A-Za-z0-9_])(?P<name>[A-Za-z_][A-Za-z0-9_]*)=")

# One fragment of a shell word: shlex-quoted inside an outer single-quoted string
# ('"'"'a b'"'"'), ANSI-C quoted ($'a b'), single-quoted, double-quoted, or one bare
# character. Bare characters keep backslash escapes (a\ b) and exclude quotes,
# whitespace and shell operators so an outer quote is never consumed.
_FRAGMENT_PATTERN = (
    r"(?:'\"'\"'[^\n]*?'\"'\"'|\$'(?:[^'\\\n]|\\.)*'|'[^']*'|\"(?:[^\"\\]|\\.)*\"|\\.|[^\s'\";&|<>()\\])"
)
# A shell word is adjacent fragments: shlex.quote("a'b") is 'a'"'"'b', one word.
_VALUE_PATTERN = rf"(?:{_FRAGMENT_PATTERN})+"
_VALUE = re.compile(_VALUE_PATTERN)
# NAME=value as one quoted word (docker's -e 'HF_TOKEN=a b'): the value runs to the closing quote
# and on through any fragments joined to it.
_UNTIL_QUOTE = {"'": re.compile(r"[^'\n]*'"), '"': re.compile(r'[^"\n]*"')}

_SECRET_FLAG = re.compile(
    r"(?P<flag>(?<![A-Za-z0-9_-])--(?:(?:hf[-_])?token|password|api[-_]key))"
    rf"(?P<sep>=|(?:\s|\\\n)+){_VALUE_PATTERN}",
    re.IGNORECASE,
)


def _is_secret_name(name):
    words = name.upper().split("_")
    if words[-1] in _LOCATION_WORDS:
        return False
    if _SECRET_WORDS.intersection(words):
        return True
    return any(first == "API" and second == "KEY" for first, second in zip(words, words[1:]))


def _redact_assignments(text):
    parts = []
    pos = 0
    for match in _ASSIGNMENT.finditer(text):
        if match.start() < pos or not _is_secret_name(match["name"]):
            continue
        value_start = match.end()
        before = text[match.start() - 1] if match.start() else ""
        quoted = _UNTIL_QUOTE[before].match(text, value_start) if before in _UNTIL_QUOTE else None
        if quoted:
            value_end = quoted.end() - 1
            joined = _VALUE.match(text, quoted.end())
            if joined:
                # Keep the word's closing quote so the logged command stays balanced.
                value_end = joined.end() - (text[joined.end() - 1] == before)
        else:
            bare = _VALUE.match(text, value_start)
            value_end = bare.end() if bare else value_start
        if value_end == value_start:
            continue
        parts.append(text[pos:value_start])
        parts.append(REDACTED)
        pos = value_end
    if not parts:
        return text
    parts.append(text[pos:])
    return "".join(parts)


def redact_secrets(text):
    """
    Return text with credential values replaced by ``<redacted>``, for logging.

    Masks the value of:
      - NAME=value where NAME has TOKEN, PASSWORD, PASSWD, SECRET or API_KEY as a
        whole "_"-separated word and its last word is not FILE, PATH or DIR
        (case-insensitive);
      - the flags --token, --hf-token/--hf_token, --password and --api-key/--api_key.

    Use the result only for log output; always execute the original string.
    Non-string and empty input is returned unchanged. Runs in time linear in len(text).
    """
    if not text or not isinstance(text, str):
        return text
    if "=" in text:
        text = _redact_assignments(text)
    if "--" in text:
        text = _SECRET_FLAG.sub(lambda m: f"{m['flag']}{m['sep']}{REDACTED}", text)
    return text


# A POSIX environment variable name. Unlike a value, a name CANNOT be quoted --
# ``export <name>=value`` requires it bare -- so anything outside this charset is
# shell syntax rather than data: a key of ``X; rm -rf /`` would otherwise run the
# rm on every node, because this prefix is prepended to every remote command.
#
# \A and \Z rather than ^ and $, because ``$`` also matches immediately BEFORE a
# final newline: an anchored ``$`` pattern accepts "FOO\n" under re.match, which
# is the hole that made the first version of this check useless. The TransferBench
# callers share this constant, so it has to hold whichever matcher they reach for
# instead of depending on every one of them picking fullmatch.
ENV_VAR_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


def env_var_problem(key, value):
    '''
    Return a problem string if this env_vars entry cannot be safely emitted as a
    shell export, else None.

    Two things are checked, because both reach a remote shell command:

      * the NAME must be a legal environment variable name. Values are made safe
        by shlex.quote, but a name has to appear bare after ``export``, so an
        illegal one is shell syntax and cannot be escaped into safety.
      * the VALUE must be a string. ``123`` is not: the prepend/append detection
        below calls ``.endswith`` on it and raises AttributeError, which callers
        do not expect from building a command prefix.

    Exposed separately so a caller with a validation chokepoint of its own can
    report the problem the way it reports every other config problem.
    '''
    if not isinstance(key, str) or not ENV_VAR_NAME_RE.fullmatch(key):
        return (
            f"env_vars key {key!r} is not a valid environment variable name "
            f"(expected letters, digits and underscore, not starting with a digit); "
            f"the name is interpolated into every remote command and cannot be quoted"
        )
    if not isinstance(value, str):
        return f"env_vars[{key!r}] must be a string, got {type(value).__name__}"
    return None


def build_env_prefix(env_vars):
    """
    Build a shell-safe export prefix from environment variables.

    Supported patterns:
      - <prefix>:$VAR   (prepend)
      - $VAR:<suffix>   (append)

    Unsupported patterns (treated as literal values):
      - Cross-variable expansion (e.g., FOO=$BAR)
      - Shell substitution (e.g., $(...), `...`)
      - Parameter expansion (e.g., ${VAR:-default})

    An entry that cannot be emitted safely (illegal name, non-string value) is
    SKIPPED with a warning rather than raising: this prefix is built while the
    orchestrator is being constructed, for every suite, so raising here would
    surface as a traceback instead of a reportable problem. Skipping keeps the
    unsafe text out of the remote command -- the variable simply is not set,
    which is what an illegal name would have produced anyway.

    Args:
        env_vars: Mapping of environment variables to export. A non-mapping is
            treated as "nothing to export" for the same reason.

    Returns:
        A string suitable for prefixing a shell command, e.g.:
            "export PATH=/x:$PATH ; export FOO='bar'"
        or an empty string if env_vars is empty or nothing survived.
    """
    if not env_vars:
        return ""

    if not isinstance(env_vars, dict):
        log.warning(
            "Ignoring cluster file env_vars: expected a mapping of name to value, got %s",
            type(env_vars).__name__,
        )
        return ""

    exports = []

    for key, value in env_vars.items():
        problem = env_var_problem(key, value)
        if problem:
            log.warning("Cluster file %s; it is not exported on the nodes", problem)
            continue

        marker = f"${key}"

        # Case 1: Prepend to existing variable (e.g., PATH=/x:$PATH)
        if value.endswith(":" + marker):
            prefix = value[: -(len(marker) + 1)]
            exports.append(f"export {key}={shlex.quote(prefix)}:${key}")

        # Case 2: Append to existing variable (e.g., PATH=$PATH:/x)
        elif value.startswith(marker + ":"):
            suffix = value[len(marker) + 1 :]
            exports.append(f"export {key}=${key}:{shlex.quote(suffix)}")

        # Case 3: Treat as a literal value (fully quoted)
        else:
            exports.append(f"export {key}={shlex.quote(value)}")

    return " ; ".join(exports)
