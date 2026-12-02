'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from enum import Enum
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# Auth constants
AUTH_HEADER = "Authorization"
AUTH_SCHEME = "Bearer"
# Bootstrap token file under RunLayout's agent_dir (mode 0600). The token is static for the
# job's lifetime, so callers should read it once at process startup and cache it in memory
# rather than re-reading it per request.
AUTH_TOKEN_FILENAME = "secret"

# Path constants
REGISTER_PATH = "/v1/register"
EXEC_PATH = "/v1/exec"
SHUTDOWN_PATH = "/v1/shutdown"
HEALTH_PATH = "/v1/health"
# Kubelet probes carry no token, so these answer only {"ok": true}.
HEALTHZ_PATH = "/healthz"
READYZ_PATH = "/readyz"
# Specs live on the shared FS so the bearer token alone cannot choose what runs.
EXEC_SPEC_DIRNAME = "exec"
EXEC_SPEC_ID_PATTERN = r"^[0-9a-f]{32}$"

# Limits constants
MAX_INLINE_RESPONSE_BYTES = 4 * 1024 * 1024  # INLINE output beyond this is truncated

# Timing constants
# How long the agent gives a process group between SIGTERM and SIGKILL. Part of the protocol, not
# an agent-private detail: /v1/exec only responds once termination finishes, so a caller's HTTP read
# deadline has to allow for this on top of the requested cmd timeout.
TERMINATE_GRACE_PERIOD_SECONDS = 10.0


class RegisterStatus(str, Enum):
    '''Whether a worker's agent came up, or could not and is reporting why'''

    OK = "ok"
    FAILED = "failed"


class RegisterRequest(BaseModel):
    '''Data model for a agent to register itself with the server'''

    rank: int = Field(ge=0)
    hostname: str
    port: int = Field(gt=0, le=65535)
    status: RegisterStatus = RegisterStatus.OK  # workers older than the field send none
    reason: str | None = None


class RegisterResponse(BaseModel):
    '''Response regarding agents registration request'''

    ok: bool


class ExecOutputMode(str, Enum):
    '''Selects how ExecResponse reports captured output'''

    INLINE = "inline"
    FILE = "file"
    EXIT_CODE_ONLY = "exit_code_only"


class ExecSpec(BaseModel):
    '''What /v1/exec runs under /bin/sh -c. The client writes it to an owner-only file under
    agent_dir/EXEC_SPEC_DIRNAME so the bearer token alone cannot choose what runs.'''

    model_config = ConfigDict(extra="forbid")
    cmd: str
    env: dict[str, str]
    cwd: Path


class ExecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec_id: str = Field(pattern=EXEC_SPEC_ID_PATTERN)
    timeout: int | None  # some tests / benchmarks are long running require None timeout
    inactivity_timeout: int | None  # None disables the inactivity bound
    cmd_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")  # becomes a filename under out_path; no separators or dots
    out_path: Path | None  # directory for cmd_id.stdout/cmd_id.stderr; required when output_mode is FILE
    output_mode: ExecOutputMode

    @model_validator(mode="after")
    def _out_path_required_for_file_mode(self):
        if self.output_mode == ExecOutputMode.FILE and self.out_path is None:
            raise ValueError("out_path is required when output_mode is FILE")
        return self

    @model_validator(mode="after")
    def _inactivity_timeout_requires_captured_output(self):
        if self.inactivity_timeout is not None and self.output_mode == ExecOutputMode.EXIT_CODE_ONLY:
            raise ValueError(
                "inactivity_timeout requires output_mode INLINE or FILE "
                "(EXIT_CODE_ONLY discards output, so activity can't be observed)"
            )
        return self


class ExecResponse(BaseModel):
    '''
    Successful remote cmd execution (regardless of the cmd result) returns ExecResponse.
    Field applicability depends on the request's output_mode:
      INLINE: stdout/stderr hold the full captured output; truncated reflects MAX_INLINE_RESPONSE_BYTES
      FILE: stdout/stderr hold a trailing preview only; stdout_path/stderr_path hold the full output on shared FS
      EXIT_CODE_ONLY: only exit_code is set, every other field is None
    timed_out is set whenever the process was killed for exceeding timeout or inactivity_timeout; when
    True, exit_code reflects the kill signal (negative) and stdout/stderr (if applicable) hold only
    whatever output was captured before the process was killed.
    '''

    exit_code: int | None  # asyncio.create_subprocess_exec return returncode int | None
    stdout: list[str] | None
    stderr: list[str] | None
    stdout_path: Path | None
    stderr_path: Path | None
    truncated: bool | None  # set for INLINE mode only; None when not applicable
    timed_out: bool


class ErrorResponse(BaseModel):
    '''Agent / Transport failure returns error response'''

    errors: list[str]


class HealthResponse(BaseModel):
    '''Check status of current agent'''

    ok: bool
    run_id: str | None = None  # lets a caller tell this run's agent from another process on the port


class ProbeResponse(BaseModel):
    '''Token-free liveness answer for scheduler probes'''

    ok: bool


class ShutdownRequest(BaseModel):
    '''Request agent shutdown'''


class ShutdownResponse(BaseModel):
    '''Respond to shutdown requests'''

    ok: bool


# Upload/Download models are not implemented as the ranks can directly read and write data into the shared FS
# Serialization and Deserialization would be done by pydantic - .model_dump_json()/.model_validate_json()

T = TypeVar("T", bound=BaseModel)


class MessageParseError(Exception):
    '''Raised when an inbound request/response body fails to validate against its schema'''


def parse_message(model_cls: type[T], raw: str) -> T:
    '''Deserialize raw JSON into model_cls, wrapping pydantic's ValidationError uniformly'''
    try:
        return model_cls.model_validate_json(raw)
    except ValidationError as exc:
        raise MessageParseError(str(exc)) from exc
