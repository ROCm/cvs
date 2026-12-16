'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
'''

from __future__ import annotations

import json
import re
import shlex
from typing import Any, Mapping, Optional

from cvs.lib.utils.verdict import _check_one

JsonDict = dict[str, Any]

# Accuracy threshold kinds: min is a floor, target a flat legacy value with a tolerance band.
LM_EVAL_EXPECTED_KINDS = ("min", "target")

# Keys passed from scoring_config into LmEvalBenchmark.check_results().
LM_EVAL_CHECK_RESULT_KEYS = (
    "task_name",
    "parse_metric",
    "expected",
    "expected_kind",
    "metric_key",
    "tasks",
    "tolerance_frac",
    "log_path",
    "label",
)


class OpenAIProbe:
    """OpenAI-compatible HTTP smoke tests (stdlib probe script + validation)."""

    TIMEOUT_S = 120.0
    CHAT_MAX_TOKENS = 8
    COMPLETION_MAX_TOKENS = 50
    STRUCTURED_BOOK_MAX_TOKENS = 256

    CHAT_USER = "Reply with exactly one word: OK."
    COMPLETION_PROMPT = "The capital of France is"
    STRUCTURED_BOOK_SYSTEM = "Respond with a single JSON object only. No markdown or text outside the JSON."
    STRUCTURED_BOOK_USER = (
        "Return one book as a JSON object with keys: title (string), author (string), year (integer), genre (string)."
    )

    STEP_TITLES: dict[str, str] = {
        "model_endpoint": "Model endpoint — GET /v1/models",
        "chat_completion_endpoint": "Chat completion endpoint — POST /v1/chat/completions",
        "completion_endpoint": "Completion endpoint — POST /v1/completions",
        "structured_output_book": (
            "Structured output (book) — POST /v1/chat/completions (response_format: json_object)"
        ),
    }

    _FAILURE_MARKER = "OpenAI-compatible probe failed port="

    _REASONING_MODEL_MARKERS = (
        "deepseek-r1",
        "deepseek_r1",
        "qwq",
        "qwen3.5",
        "qwen3",
        "glm-5",
        "o1-",
        "o3-",
        "reasoning",
    )

    @classmethod
    def _assistant_text(cls, msg: Mapping[str, Any]) -> str:
        content = str(msg.get("content") or "").strip()
        if content:
            return content
        return str(msg.get("reasoning_content") or "").strip()

    @classmethod
    def _extract_json_object(cls, text: str) -> dict[str, Any] | None:
        """Parse a JSON object from assistant text, including ```json fences."""
        raw = str(text or "").strip()
        if not raw:
            return None
        candidates = [raw]
        fenced = re.match(
            r"^```(?:json)?\s*\n?(.*?)\n?```\s*$",
            raw,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if fenced:
            candidates.insert(0, fenced.group(1).strip())
        for candidate in candidates:
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        start = raw.find("{")
        while start != -1:
            depth = 0
            for idx in range(start, len(raw)):
                ch = raw[idx]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(raw[start : idx + 1])
                        except json.JSONDecodeError:
                            break
                        if isinstance(obj, dict):
                            return obj
                        break
            start = raw.find("{", start + 1)
        return None

    @classmethod
    def _validate_book_json(cls, obj: Mapping[str, Any]) -> str | None:
        for key in ("title", "author", "year", "genre"):
            if key not in obj:
                return f"JSON missing {key!r}"
            v = obj[key]
            if key == "year":
                if isinstance(v, (int, float)):
                    continue
                if not str(v).strip():
                    return "JSON year empty"
            elif not str(v).strip():
                return f"JSON field {key!r} empty"
        return None

    @classmethod
    def _is_reasoning_model(cls, model_id: str) -> bool:
        mid = (model_id or "").lower()
        return any(marker in mid for marker in cls._REASONING_MODEL_MARKERS)

    @classmethod
    def probe_script(
        cls,
        port: int,
        model: str,
        *,
        host: str = "0.0.0.0",
        timeout_s: float = TIMEOUT_S,
        chat_max_tokens: int = CHAT_MAX_TOKENS,
        completion_max_tokens: int = COMPLETION_MAX_TOKENS,
        structured_book_max_tokens: int = STRUCTURED_BOOK_MAX_TOKENS,
    ) -> str:
        """Stdlib-only Python source for docker exec / orch.exec."""
        chat_messages = [{"role": "user", "content": cls.CHAT_USER}]
        book_messages = [
            {"role": "system", "content": cls.STRUCTURED_BOOK_SYSTEM},
            {"role": "user", "content": cls.STRUCTURED_BOOK_USER},
        ]
        return "\n".join(
            [
                "import json, urllib.request, urllib.error",
                f"PORT = {int(port)}",
                f"TIMEOUT = {float(timeout_s)}",
                f"CHAT_MAX = {int(chat_max_tokens)}",
                f"COMP_MAX = {int(completion_max_tokens)}",
                f"BOOK_MAX = {int(structured_book_max_tokens)}",
                f"MODEL = {json.dumps(model)}",
                f'BASE = "http://{host}:{int(port)}"',
                "",
                "def req(method, path, body=None):",
                "    url = BASE + path",
                "    data = None if body is None else json.dumps(body).encode('utf-8')",
                "    hdrs = {}",
                "    if body is not None:",
                '        hdrs["Content-Type"] = "application/json"',
                "    r = urllib.request.Request(url, data=data, headers=hdrs, method=method)",
                "    try:",
                "        with urllib.request.urlopen(r, timeout=TIMEOUT) as resp:",
                '            raw = resp.read().decode("utf-8", errors="replace")',
                "            code = int(getattr(resp, 'status', 200))",
                "            try:",
                "                return code, json.loads(raw) if raw else {}",
                "            except json.JSONDecodeError:",
                "                return code, raw",
                "    except urllib.error.HTTPError as e:",
                '        raw = e.read().decode("utf-8", errors="replace")',
                "        try:",
                "            return int(e.code), json.loads(raw) if raw else {}",
                "        except json.JSONDecodeError:",
                "            return int(e.code), raw",
                "",
                "out = {}",
                'out["model_endpoint"] = req("GET", "/v1/models")',
                'out["chat_completion_endpoint"] = req("POST", "/v1/chat/completions", {',
                '    "model": MODEL,',
                f'    "messages": {json.dumps(chat_messages)},',
                '    "max_tokens": CHAT_MAX,',
                '    "temperature": 0.0,',
                "})",
                'out["completion_endpoint"] = req("POST", "/v1/completions", {',
                '    "model": MODEL,',
                f'    "prompt": {json.dumps(cls.COMPLETION_PROMPT)},',
                '    "max_tokens": COMP_MAX,',
                '    "temperature": 0.0,',
                "})",
                'out["structured_output_book"] = req("POST", "/v1/chat/completions", {',
                '    "model": MODEL,',
                f'    "messages": {json.dumps(book_messages)},',
                '    "max_tokens": BOOK_MAX,',
                '    "temperature": 0.0,',
                '    "response_format": {"type": "json_object"},',
                "})",
                "print(json.dumps(out, default=str))",
            ]
        )

    @classmethod
    def log_results(cls, results: dict[str, tuple[int, Any]], logger: Any) -> None:
        """One headed block per endpoint for logs / HTML capture."""
        for step, (code, body) in results.items():
            title = cls.STEP_TITLES.get(step, step)
            logger.info("#================ %s ================#", title)
            logger.info("HTTP status: %s", code)
            if isinstance(body, (dict, list)):
                try:
                    logger.info("Body:\n%s", json.dumps(body, indent=2, default=str))
                except (TypeError, ValueError):
                    logger.info("Body: %s", body)
            else:
                logger.info("Body: %s", body)

    @classmethod
    def check_results(
        cls,
        results: dict[str, tuple[int, Any]],
        *,
        port: Any,
        logger: Optional[Any] = None,
    ) -> tuple[bool, Optional[str]]:
        """
        Each step: HTTP 200, JSON object body, and minimal useful content.
        """
        failures: list[str] = []

        def _fail(detail: str) -> None:
            failures.append(detail)
            if logger is not None:
                logger.info(
                    "OpenAI-compatible probe check FAILED: %s port=%r",
                    detail,
                    port,
                )

        for step, (code, body) in results.items():
            title = cls.STEP_TITLES.get(step, step)
            if code != 200:
                _fail(f"{title} (step={step!r}): HTTP status={code} body={body!r}")
                continue
            if body is None:
                _fail(f"{title}: response body is None")
                continue
            if not isinstance(body, dict):
                _fail(f"{title}: body is not a JSON object ({type(body).__name__})")
                continue

            if step == "model_endpoint":
                data = body.get("data")
                if not isinstance(data, list) or not data:
                    _fail(f"{title}: missing or empty models list")
                    continue
                first = data[0]
                if not isinstance(first, dict) or not str(first.get("id") or first.get("model") or "").strip():
                    _fail(f"{title}: no model id in models response")
                continue

            if not str(body.get("model") or "").strip():
                _fail(f"{title}: response has no model field")
                continue

            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                _fail(f"{title}: missing or empty choices")
                continue
            ch0 = choices[0]
            if not isinstance(ch0, dict):
                _fail(f"{title}: choices[0] is not an object")
                continue

            if step == "completion_endpoint":
                if not str(ch0.get("text") or "").strip():
                    _fail(f"{title}: empty completion text")
                continue

            if step in ("chat_completion_endpoint", "structured_output_book"):
                msg = ch0.get("message")
                if not isinstance(msg, dict):
                    _fail(f"{title}: choices[0].message is not an object")
                    continue
                text = cls._assistant_text(msg)
                if not text:
                    _fail(f"{title}: empty assistant content")
                    continue
                if step == "structured_output_book":
                    content_raw = str(msg.get("content") or "").strip()
                    model_id = str(body.get("model") or "")
                    obj = cls._extract_json_object(content_raw) if content_raw else None
                    if obj is not None:
                        book_err = cls._validate_book_json(obj)
                        if book_err:
                            _fail(f"{title}: {book_err}")
                    elif content_raw:
                        if cls._is_reasoning_model(model_id):
                            continue
                        _fail(f"{title}: assistant content is not JSON")
                    elif not cls._is_reasoning_model(model_id):
                        _fail(f"{title}: empty assistant content")
                continue

        if failures:
            return False, f"{cls._FAILURE_MARKER}{port!r}: " + " | ".join(failures)
        return True, None

    @classmethod
    def summarize_results(
        cls,
        results: dict[str, tuple[int, Any]],
        ok: bool,
        err: Optional[str],
    ) -> list[str]:
        """Human-readable per-step pass/fail lines for logs and inf_res_dict."""
        failure_parts: list[str] = []
        if not ok and err and err.startswith(cls._FAILURE_MARKER):
            rest = err[len(cls._FAILURE_MARKER) :]
            colon_idx = rest.find(": ")
            if colon_idx != -1:
                failure_parts = [p.strip() for p in rest[colon_idx + 2 :].split("|")]

        summary: list[str] = []
        for step, (status, _content) in results.items():
            title = cls.STEP_TITLES.get(step, step)
            if ok:
                outcome = "Pass" if status == 200 else "Fail"
            elif status != 200:
                outcome = "Fail"
            elif any(p.startswith(title) or p.startswith(f"{title} (step=") for p in failure_parts):
                outcome = "Fail"
            else:
                outcome = "Pass"
            summary.append(f"{title} -> {outcome} ({status})")
        return summary


class LmEvalBenchmark:
    """lm-eval helpers for OpenAI-compatible local-* adapters."""

    DEFAULT_NUM_CONCURRENT = "4"
    DEFAULT_NUM_FEWSHOT = "5"
    DEFAULT_BATCH_SIZE = "auto"
    DEFAULT_LM_EVAL_MODEL = "local-completions"
    DEFAULT_EXEC_TIMEOUT_SEC = 7200
    DEFAULT_TOLERANCE_FRAC = 0.05

    @staticmethod
    def parse_metric_value(text: str, task: str, metric: str) -> float | None:
        """Parse a metric value from lm-eval's ASCII results table."""
        m = re.search(
            rf"{re.escape(metric)}\s*\|\s*[^|\n]+\|\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            flags=re.I,
        )
        return float(m.group(1)) if m else None

    @staticmethod
    def openai_base_url(port: int, lm_eval_model: str, host: str = "0.0.0.0") -> str:
        """Build base_url for lm-eval's local-completions / local-chat-completions."""
        path = "/v1/chat/completions" if "chat" in lm_eval_model.lower() else "/v1/completions"
        return f"http://{host}:{int(port)}{path}"

    @classmethod
    def build_model_args(
        cls,
        *,
        model_id: str,
        base_url: str,
        num_concurrent: str,
        extra_model_args: str = "",
    ) -> str:
        model_args = f"model={model_id},base_url={base_url},num_concurrent={num_concurrent},tokenized_requests=False"
        extra = str(extra_model_args or "").strip()
        if extra:
            model_args = f"{model_args},{extra}"
        return model_args

    @classmethod
    def build_command(
        cls,
        *,
        lm_eval_model: str,
        model_id: str,
        base_url: str,
        tasks: str,
        num_fewshot: str,
        batch_size: str,
        num_concurrent: str,
        limit: str = "",
        extra_model_args: str = "",
        log_path: str,
        pip_install: bool = True,
    ) -> str:
        """
        Inner shell fragment to run lm-eval (no docker/ssh).
        Caller handles mkdir, source env, docker exec, etc.
        """
        limit_s = str(limit or "").strip()
        limit_arg = f" --limit {limit_s}" if limit_s else ""
        model_args_q = shlex.quote(
            cls.build_model_args(
                model_id=model_id,
                base_url=base_url,
                num_concurrent=num_concurrent,
                extra_model_args=extra_model_args,
            )
        )
        parts: list[str] = []
        if pip_install:
            parts.append("pip install -q 'lm-eval[api]'")
        parts.append(
            "python3 -m lm_eval "
            f"--model {lm_eval_model} "
            f"--model_args {model_args_q} "
            f"--tasks {tasks} "
            f"--num_fewshot {num_fewshot} "
            f"--batch_size {batch_size}"
            f"{limit_arg} "
            f"2>&1 | tee {shlex.quote(log_path)}"
        )
        return " && ".join(parts)

    @classmethod
    def check_results(
        cls,
        text: str,
        *,
        task_name: str,
        parse_metric: str,
        expected: float,
        metric_key: str,
        tasks: str = "",
        tolerance_frac: float = DEFAULT_TOLERANCE_FRAC,
        log_path: str = "",
        label: str = "",
        expected_kind="target",
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        """
        Validate lm-eval stdout after exec.

        Returns ``(ok, summary, err)`` where summary is::

            {"task", "metric_key", "actual", "expected"}
        """
        display = label or task_name
        log_hint = f" (see {log_path})" if log_path else ""

        # A bad kind is a configuration error rather than a score miss, so raise instead of returning a miss.
        if expected_kind not in LM_EVAL_EXPECTED_KINDS:
            raise ValueError(
                f"lm-eval {display}: accuracy kind {expected_kind!r} is not one of {', '.join(LM_EVAL_EXPECTED_KINDS)}"
            )

        if not text or not str(text).strip():
            return False, None, f"lm-eval {display} produced no output"
        if re.search(r"Traceback \(most recent call last\)", text):
            return False, None, f"lm-eval {display} failed: Python traceback in output"
        if not re.search(re.escape(task_name), text, re.I):
            return (
                False,
                None,
                f"lm-eval {display} output missing {task_name!r} results{log_hint}",
            )

        actual = cls.parse_metric_value(text, task_name, parse_metric)
        if actual is None:
            return (
                False,
                None,
                f"could not parse lm-eval table score for {task_name} / {parse_metric}",
            )

        expected_f = float(expected)
        short_metric = "flexible-extract" if "flexible" in metric_key.lower() else parse_metric
        # A legacy flat value is a target with a symmetric tolerance; min is a floor (verdict._check_one).
        if expected_kind == "target":
            spec = {"kind": "within", "value": expected_f, "tolerance_pct": tolerance_frac * 100}
        else:
            spec = {"kind": expected_kind, "value": expected_f}
        violation = _check_one(short_metric, actual, spec)
        if violation:
            err = f"{task_name} {violation}"
            summary = {
                "task": str(tasks or task_name),
                "metric_key": metric_key,
                "actual": float(actual),
                "expected": expected_f,
                "passed": False,
            }
            return False, summary, err
        summary = {
            "task": str(tasks or task_name),
            "metric_key": metric_key,
            "actual": float(actual),
            "expected": expected_f,
            "passed": True,
        }
        return True, summary, None

    @classmethod
    def prepare(
        cls,
        i_dict: Mapping[str, Any],
        *,
        port: int,
        host: str = "0.0.0.0",
        model_id: str,
        task_name: str,
        default_tasks: str,
        default_metric: str,
        default_metric_key: str,
        log_dir: str,
        log_basename: str,
        default_num_concurrent: str = DEFAULT_NUM_CONCURRENT,
    ) -> tuple[str, dict[str, Any]]:
        """
        Resolve config and build the inner lm-eval shell command.

        Returns ``(inner_cmd, scoring_config)``.
        """
        lm_eval_model = str(i_dict.get("lm_eval_model", cls.DEFAULT_LM_EVAL_MODEL))
        base_url = cls.openai_base_url(port, lm_eval_model, host=host)
        num_concurrent = str(i_dict.get("num_concurrent", default_num_concurrent))
        tasks = str(i_dict.get("tasks", default_tasks))
        num_fewshot = str(i_dict.get("num_fewshot", cls.DEFAULT_NUM_FEWSHOT))
        batch_size = str(i_dict.get("batch_size", cls.DEFAULT_BATCH_SIZE))
        limit = str(i_dict.get("limit", "")).strip()
        extra_model_args = str(i_dict.get("extra_model_args", "")).strip()
        exec_timeout_sec = int(i_dict.get("exec_timeout_sec", cls.DEFAULT_EXEC_TIMEOUT_SEC))
        tolerance_frac = float(i_dict.get("tolerance_frac", cls.DEFAULT_TOLERANCE_FRAC))
        log_path = f"{log_dir.rstrip('/')}/benchmark_node/{log_basename}"

        expected_block = i_dict.get("expected_results") or {}
        if not isinstance(expected_block, Mapping):
            raise ValueError("expected_results must be a mapping")
        task_expected = expected_block.get(task_name) or {}
        if not isinstance(task_expected, Mapping):
            raise ValueError(f"expected_results[{task_name!r}] must be a mapping")
        if default_metric_key not in task_expected:
            raise KeyError(f"expected_results[{task_name!r}][{default_metric_key!r}] missing")
        expected = float(task_expected[default_metric_key])
        kinds_block = i_dict.get("expected_kinds") or {}
        if not isinstance(kinds_block, Mapping):
            raise ValueError("expected_kinds must be a mapping")
        task_kinds = kinds_block.get(task_name) or {}
        if not isinstance(task_kinds, Mapping):
            raise ValueError(f"expected_kinds[{task_name!r}] must be a mapping")
        if default_metric_key in task_kinds:
            expected_kind = task_kinds[default_metric_key]
        else:
            expected_kind = "target"

        inner_cmd = cls.build_command(
            lm_eval_model=lm_eval_model,
            model_id=model_id,
            base_url=base_url,
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            num_concurrent=num_concurrent,
            limit=limit,
            extra_model_args=extra_model_args,
            log_path=log_path,
            pip_install=bool(i_dict.get("pip_install", True)),
        )

        scoring_config: dict[str, Any] = {
            "task_name": task_name,
            "parse_metric": default_metric,
            "metric_key": default_metric_key,
            "expected": expected,
            "expected_kind": expected_kind,
            "tasks": tasks,
            "tolerance_frac": tolerance_frac,
            "log_path": log_path,
            "exec_timeout_sec": exec_timeout_sec,
            "label": str(i_dict.get("label", task_name)),
            "lm_eval_model": lm_eval_model,
            "base_url": base_url,
        }
        return inner_cmd, scoring_config

    @classmethod
    def check_kwargs_from_scoring(cls, scoring: Mapping[str, Any]) -> dict[str, Any]:
        """Extract kwargs for check_results() from a scoring_config dict."""
        return {k: scoring[k] for k in LM_EVAL_CHECK_RESULT_KEYS}

    @classmethod
    def fallback_summary(
        cls,
        scoring: Mapping[str, Any],
        *,
        actual: float | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "task": str(scoring.get("tasks") or scoring["task_name"]),
            "metric_key": scoring["metric_key"],
            "actual": actual,
            "expected": float(scoring["expected"]),
            "passed": False,
            "error": error,
        }


LONG_CTX_NIAH_CHECK_RESULT_KEYS = (
    "task_name",
    "metric_key",
    "expected",
    "tolerance_frac",
    "log_path",
    "label",
)


class LongContextNiahBenchmark:
    """Needle-in-a-haystack long-context accuracy via POST /v1/chat/completions."""

    DEFAULT_METRIC_KEY = "pass_rate"
    DEFAULT_TASK_NAME = "long_ctx_niah"
    DEFAULT_TOLERANCE_FRAC = 0.05
    DEFAULT_EXEC_TIMEOUT_SEC = 21600
    DEFAULT_REQUEST_TIMEOUT_SEC = 7200

    @classmethod
    def probe_script(
        cls,
        *,
        port: int,
        model: str,
        isl: int,
        osl: int,
        num_prompts: int,
        seed: int,
        host: str = "0.0.0.0",
        request_timeout_sec: int = DEFAULT_REQUEST_TIMEOUT_SEC,
        local_files_only: bool = False,
        enable_thinking=None,
    ) -> str:
        """Python source run inside benchmark container (docker exec)."""
        tok_extra = ", local_files_only=True" if local_files_only else ""
        return "\n".join(
            [
                "import json, random, re, string, sys, urllib.error, urllib.request",
                "",
                "def _pip_transformers():",
                "    import subprocess",
                "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers'])",
                "",
                "try:",
                "    from transformers import AutoTokenizer",
                "except Exception:",
                "    _pip_transformers()",
                "    from transformers import AutoTokenizer",
                "",
                f"PORT = {int(port)}",
                f"MODEL = {json.dumps(model)}",
                f"TARGET_ISL = {int(isl)}",
                f"MAX_TOKENS = {int(osl)}",
                f"NUM_PROMPTS = {int(num_prompts)}",
                f"SEED = {int(seed)}",
                f"REQ_TIMEOUT = {float(request_timeout_sec)}",
                f"ENABLE_THINKING = {repr(enable_thinking)}",
                f'BASE = "http://{host}:{int(port)}"',
                'URL = BASE + "/v1/chat/completions"',
                "",
                "def norm(s):",
                "    return re.sub(r'\\s+', '', str(s or '').lower())",
                "",
                "def reply_text(obj):",
                '    choices = obj.get("choices") or []',
                "    if not choices:",
                '        raise RuntimeError("empty choices")',
                "    choice = choices[0] or {}",
                '    msg = choice.get("message") or {}',
                "    parts = [",
                '        msg.get("content"),',
                '        msg.get("reasoning_content"),',
                '        choice.get("text"),',
                "    ]",
                '    return "\\n".join(str(p or "") for p in parts)',
                "",
                "def found(expected, actual):",
                "    if not actual:",
                "        return False",
                "    if norm(expected) in norm(actual):",
                "        return True",
                "    stripped = re.sub(r'<think>.*?</think>', ' ', actual, flags=re.I | re.S)",
                "    if '</think>' in actual.lower():",
                "        stripped = actual.rsplit('</think>', 1)[-1]",
                "    if norm(expected) in norm(stripped):",
                "        return True",
                "    for token in re.findall(r'NEEDLE-[A-Z0-9]{8}', actual, flags=re.I):",
                "        if norm(token) == norm(expected):",
                "            return True",
                "    return False",
                "",
                "def chat(prompt):",
                "    body = {",
                '        "model": MODEL,',
                '        "messages": [{"role": "user", "content": prompt}],',
                '        "max_tokens": MAX_TOKENS,',
                '        "temperature": 0.0,',
                "    }",
                "    if ENABLE_THINKING is not None:",
                '        body["chat_template_kwargs"] = {"thinking": ENABLE_THINKING, "enable_thinking": ENABLE_THINKING}',
                "    data = json.dumps(body).encode('utf-8')",
                '    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"}, method="POST")',
                "    with urllib.request.urlopen(req, timeout=REQ_TIMEOUT) as resp:",
                "        raw = resp.read().decode('utf-8', errors='replace')",
                "    obj = json.loads(raw)",
                "    return reply_text(obj)",
                "",
                "def build_prompt(tok, needle):",
                '    prefix = "The passkey is %s. " % needle',
                '    suffix = "\\n\\nWhat is the passkey? Reply with only the passkey."',
                "    if ENABLE_THINKING is False:",
                '        suffix = "\\n\\n/no_think\\nWhat is the passkey? Reply with only the passkey. Do not think."',
                "    prefix_ids = tok.encode(prefix, add_special_tokens=False)",
                "    suffix_ids = tok.encode(suffix, add_special_tokens=False)",
                "    filler_budget = TARGET_ISL - len(prefix_ids) - len(suffix_ids)",
                "    if filler_budget < 1:",
                '        raise RuntimeError("TARGET_ISL too small for needle prompt skeleton")',
                '    word = "foo "',
                "    word_ids = tok.encode(word, add_special_tokens=False)",
                "    if not word_ids:",
                '        raise RuntimeError("tokenizer produced empty filler word")',
                "    reps = (filler_budget // len(word_ids)) + 1",
                "    filler_ids = (word_ids * reps)[:filler_budget]",
                "    prompt_ids = prefix_ids + filler_ids + suffix_ids",
                "    if len(prompt_ids) != TARGET_ISL:",
                "        raise RuntimeError('prompt token len %d != TARGET_ISL %d' % (len(prompt_ids), TARGET_ISL))",
                "    return tok.decode(prompt_ids, skip_special_tokens=True), needle",
                "",
                "def main():",
                "    random.seed(SEED)",
                "    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True" + tok_extra + ")",
                "    results = []",
                "    correct = 0",
                "    for i in range(NUM_PROMPTS):",
                '        needle = "NEEDLE-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))',
                "        prompt, expected = build_prompt(tok, needle)",
                "        try:",
                "            actual = chat(prompt)",
                "            ok = found(expected, actual)",
                "        except Exception as e:",
                "            actual = 'ERROR: %s' % e",
                "            ok = False",
                "        correct += int(ok)",
                "        results.append({",
                '            "sample": i,',
                '            "expected": expected,',
                '            "actual": actual,',
                '            "passed": bool(ok),',
                "        })",
                "    total = len(results)",
                "    out = {",
                '        "task": "long_ctx_niah",',
                '        "metric_key": "pass_rate",',
                '        "isl": TARGET_ISL,',
                '        "osl": MAX_TOKENS,',
                '        "correct": correct,',
                '        "total": total,',
                '        "pass_rate": (float(correct) / total) if total else 0.0,',
                '        "results": results,',
                "    }",
                "    print(json.dumps(out))",
                "",
                'if __name__ == "__main__":',
                "    main()",
            ]
        )

    @classmethod
    def check_results(
        cls,
        text: str,
        *,
        task_name: str,
        metric_key: str,
        expected: float,
        tolerance_frac: float = DEFAULT_TOLERANCE_FRAC,
        log_path: str = "",
        label: str = "",
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        display = label or task_name
        log_hint = f" (see {log_path})" if log_path else ""

        if not text or not str(text).strip():
            return False, None, f"{display} produced no output"

        payload = None
        for line in reversed(str(text).splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    payload = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if not isinstance(payload, dict):
            return False, None, f"{display} output missing JSON summary{log_hint}"

        actual = payload.get(metric_key)
        if actual is None:
            return False, None, f"{display} JSON missing {metric_key!r}{log_hint}"

        actual_f = float(actual)
        expected_f = float(expected)
        passed = actual_f + tolerance_frac * abs(expected_f) >= expected_f
        summary = {
            "task": str(payload.get("task") or task_name),
            "metric_key": metric_key,
            "actual": actual_f,
            "expected": expected_f,
            "passed": passed,
            "isl": payload.get("isl"),
            "osl": payload.get("osl"),
            "correct": payload.get("correct"),
            "total": payload.get("total"),
        }
        if passed:
            return True, summary, None
        return (
            False,
            summary,
            f"{display} pass_rate {actual_f:.4f} below expected {expected_f:.4f} (tol={tolerance_frac * 100:.0f}%)",
        )

    @classmethod
    def prepare(
        cls,
        i_dict: Mapping[str, Any],
        *,
        port: int,
        host: str = "0.0.0.0",
        model_id: str,
        isl: int,
        osl: int,
        log_dir: str,
        log_basename: str,
    ) -> tuple[str, dict[str, Any]]:
        num_prompts = int(i_dict.get("num_prompts", 16))
        seed = int(i_dict.get("seed", 42))
        exec_timeout_sec = int(i_dict.get("exec_timeout_sec", cls.DEFAULT_EXEC_TIMEOUT_SEC))
        request_timeout_sec = int(i_dict.get("request_timeout_sec", cls.DEFAULT_REQUEST_TIMEOUT_SEC))
        tolerance_frac = float(i_dict.get("tolerance_frac", cls.DEFAULT_TOLERANCE_FRAC))
        local_files_only = bool(i_dict.get("local_files_only", False))
        enable_thinking = i_dict.get("enable_thinking")
        if isinstance(enable_thinking, str):
            lowered = enable_thinking.strip().lower()
            if lowered in ("true", "1", "yes"):
                enable_thinking = True
            elif lowered in ("false", "0", "no"):
                enable_thinking = False
            else:
                raise ValueError(f"enable_thinking must be a boolean, got {enable_thinking!r}")
        elif enable_thinking is not None:
            enable_thinking = bool(enable_thinking)
        log_path = f"{log_dir.rstrip('/')}/benchmark_node/{log_basename}"

        expected_block = i_dict.get("expected_results") or {}
        auto_expected = expected_block.get("auto") or {}
        if cls.DEFAULT_METRIC_KEY not in auto_expected:
            raise KeyError(f"expected_results.auto[{cls.DEFAULT_METRIC_KEY!r}] missing")
        expected = float(auto_expected[cls.DEFAULT_METRIC_KEY])

        inner_cmd = f"python3 /tmp/long_ctx_niah_probe.py 2>&1 | tee {shlex.quote(log_path)}"
        scoring = {
            "task_name": cls.DEFAULT_TASK_NAME,
            "metric_key": cls.DEFAULT_METRIC_KEY,
            "expected": expected,
            "tolerance_frac": tolerance_frac,
            "log_path": log_path,
            "exec_timeout_sec": exec_timeout_sec,
            "label": f"long_ctx_niah isl={isl}",
            "probe_kwargs": {
                "port": int(port),
                "host": host,
                "model": model_id,
                "isl": int(isl),
                "osl": int(osl),
                "num_prompts": num_prompts,
                "seed": seed,
                "request_timeout_sec": request_timeout_sec,
                "local_files_only": local_files_only,
                "enable_thinking": enable_thinking,
            },
        }
        return inner_cmd, scoring

    @classmethod
    def check_kwargs_from_scoring(cls, scoring: Mapping[str, Any]) -> dict[str, Any]:
        return {k: scoring[k] for k in LONG_CTX_NIAH_CHECK_RESULT_KEYS}
