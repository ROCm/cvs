"""Config schema for the Megatron-LM and Primus training suites (megatron_single, megatron_distributed).

The documented shape is the one ``cvs/lib/training/megatron/utils/training_config_loader.py`` loads:
a flat file with ``paths``, ``container``, ``train_params``, ``sweep`` and the verification blocks at
the root. Defaults mirror that loader and the ``setdefault`` blocks in ``megatron_lib.py`` and
``primus_lib.py``, which is where the runtime defaults actually live.

Three areas are deliberately free-form because the suite never fixes their keys: the extra
``container.runtime.args`` options, ``train_params`` keys beyond the ones the libraries read, and the
body of each ``sweep.combinations`` entry.
"""

from typing import Any, Dict, List, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class MegatronPaths(BaseModel):
    """Host paths used by the job. They must be volume-mounted into the container."""

    model_config = ConfigDict(extra="allow")

    hf_token_file: str = Field(
        description=(
            "Hugging Face token file, as seen inside the container. CVS does not read it on the machine running "
            "cvs run; each node reads it when the tokenizer download or training command runs. If the file is "
            "not visible inside the container Megatron-LM fails that stage and sets lifecycle.failed, so later "
            "stages are skipped, while Primus exports an empty HF_TOKEN and continues."
        ),
        examples=["/home/{user-id}/.hf_token"],
    )
    log_dir: str = Field(
        description=(
            "Host path where per-node training logs are written: <log_dir>/megatron-logs/<combo_id>/out-node<N>/"
            "training.log for Megatron-LM and <log_dir>/primus-logs/<combo_id>/out-node<N>/training.log for "
            "Primus. <combo_id> is the sweep combination key with non-filename characters replaced."
        ),
        examples=["/home/{user-id}/LOGS/megatron"],
    )
    scripts_dir: str = Field(
        description="Host path where the suite writes the per-rank wrapper scripts.",
        examples=["/home/{user-id}/SCRIPTS/megatron"],
    )
    data_cache_dir: str = Field(
        description=(
            "Dataset and tokenizer cache. On distributed runs it must be a shared filesystem visible on every "
            "node, and bind-mounted through container.runtime.args.volumes. Single-node runs can keep the "
            "home-directory default."
        ),
        examples=["/home/{user-id}/cache"],
    )
    rocm_dir: str = Field(
        default="",
        description="ROCm installation path inside the container. Leave empty for auto-detection.",
    )


class MegatronRuntimeArgs(BaseModel):
    """The docker run options the container runtime reads. Other docker options are passed through."""

    model_config = ConfigDict(extra="allow")

    network: str = Field(
        default="host",
        description="Docker network mode. Host networking lets NCCL and Gloo reach other nodes directly.",
    )
    ipc: str = Field(
        default="host",
        description="Docker IPC namespace. Sharing the host namespace gives the GPUs shared memory.",
    )
    privileged: bool = Field(
        default=True,
        description="Run the container privileged, which ROCm GPU and InfiniBand device access requires.",
    )
    volumes: List[str] = Field(
        default_factory=list,
        description=(
            "host:container bind mounts. At minimum mount the user home directory so log_dir and scripts_dir "
            "are reachable inside the container. Distributed configs also mount /dev/infiniband and the Broadcom "
            "driver library, and need paths.data_cache_dir mounted when it is not under the home mount. When "
            "checkpoint.enforce is true, the last <changeme>:<changeme> entry is the shared filesystem mount for "
            "checkpoint.checkpoint_dir. Entries still holding <changeme> are dropped while checkpointing is off."
        ),
        examples=[["/home/{user-id}:/home/{user-id}", "/dev/infiniband:/dev/infiniband"]],
    )
    devices: List[str] = Field(
        default_factory=list,
        description="GPU device nodes to expose. Distributed configs also add /dev/infiniband/rdma_cm.",
        examples=[["/dev/kfd", "/dev/dri"]],
    )


class MegatronRuntime(BaseModel):
    """Container runtime selection and its options."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(description="Container runtime. Only docker is supported.", examples=["docker"])
    args: MegatronRuntimeArgs = Field(
        default_factory=MegatronRuntimeArgs,
        description="Options passed to the container runtime.",
    )


class MegatronContainer(BaseModel):
    """The per-node training container."""

    model_config = ConfigDict(extra="allow")

    lifetime: Literal["no_launch", "per_run", "persistent"] = Field(
        default="per_run",
        description="When to create and destroy the container. per_run launches a fresh one for each test session.",
    )
    name: str = Field(description="Container instance name.", examples=["megatron_llama3_1_8b_single"])
    image: str = Field(
        description=(
            "Docker image to run on every node. An image name containing 'primus' (case-insensitive) selects the "
            "Primus backend; any other name selects Megatron-LM."
        ),
        examples=["<changeme>"],
    )
    runtime: MegatronRuntime = Field(description="Container runtime and its options.")
    env: Dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Environment passed to the container as docker run -e flags and flattened into the job settings. "
            "Recognised names: MASTER_ADDR (default 127.0.0.1, the rank-0 address), NCCL_SOCKET_IFNAME and "
            "GLOO_SOCKET_IFNAME (default ensf1np1), NCCL_IB_GID_INDEX (default 3), NCCL_DEBUG (default ERROR) and "
            "NCCL_IB_HCA (comma-separated InfiniBand device names, required for distributed runs). Shipped "
            "templates keep <changeme> inside the example values so loading fails until you edit them. Do not set "
            "NNODES: the suite sets it from the cluster host count."
        ),
        examples=[{"MASTER_ADDR": "127.0.0.1", "NCCL_DEBUG": "ERROR"}],
    )


class MegatronTrainParams(BaseModel):
    """Model and training knobs. Keys beyond the ones listed are passed through as free-form settings."""

    model_config = ConfigDict(extra="allow")

    model_name: str = Field(description="Model label used in log names and report filenames.", examples=["llama3.1_8B"])
    tokenizer_model: str = Field(
        default="meta-llama/Llama-3.1-70B",
        description=(
            "Hugging Face repo ID of the tokenizer and model weights. Megatron-LM also matches it against its "
            "training_scripts table to choose the training script and precision flags."
        ),
        examples=["meta-llama/Llama-3.1-8B"],
    )
    model_size: Union[str, int] = Field(
        default=70,
        description="Model size in billions of parameters.",
        examples=["8"],
    )
    sequence_length: Union[str, int] = Field(default="8192", description="Maximum context length.")
    recompute: Union[str, int] = Field(
        default="0",
        description="Activation recompute flag passed to the training backend. 1 trades compute for activation memory.",
    )
    fsdp: Union[str, int] = Field(default="0", description="FSDP flag passed to the training backend.")
    tensor_parallelism: Union[str, int] = Field(default="1", description="Tensor-parallel size.")
    pipeline_parallelism: Union[str, int] = Field(default="1", description="Pipeline-parallel size.")
    micro_batch_size: Union[str, int] = Field(
        default="2",
        description=(
            "Micro-batch size. Required when sweep is omitted; with a declared sweep the combination key "
            "supplies it for each cell."
        ),
        examples=["4"],
    )
    global_batch_size: Union[str, int] = Field(
        default="128",
        description=(
            "Global batch size. Required when sweep is omitted; with a declared sweep the combination key "
            "supplies it for each cell."
        ),
        examples=["128"],
    )
    precision: str = Field(
        default="TE_FP8",
        description=(
            "Precision tag. Required when sweep is omitted; with a declared sweep the combination key supplies "
            "it for each cell."
        ),
        examples=["BF16", "FP8"],
    )
    training_iterations: Union[str, int] = Field(
        default=10,
        description="Training steps. A sweep combination body can override it for its own cell.",
        examples=["30"],
    )
    primus_cli_overrides: Union[str, Dict[str, Any]] = Field(
        default="",
        description=(
            "Primus only: extra primus-cli arguments, as a raw string or as an object rendered to '--key value' "
            "pairs in insertion order. Megatron-LM ignores it."
        ),
        examples=["--use_backend triton", {"use_backend": "triton"}],
    )


class MegatronSmoke(BaseModel):
    """test_smoke: a small fixed cell, not a sweep.runs entry, that trains a few steps with no metric gating."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = Field(default=True, description="When false, test_smoke is skipped.")
    iters: int = Field(default=10, description="Training steps for the smoke cell.")
    micro_batch_size: str = Field(
        default="1", description="Micro-batch size for the smoke cell and for test_checkpoint."
    )
    global_batch_size: str = Field(
        default="",
        description=(
            "Global batch size for the smoke cell and for test_checkpoint. Empty lets the suite use its topology "
            "default: 8 on a single node and 16 when distributed."
        ),
        examples=["8"],
    )
    precision: str = Field(default="BF16", description="Precision tag for the smoke cell and for test_checkpoint.")


class MegatronLossCurve(BaseModel):
    """Loss-curve slope check."""

    model_config = ConfigDict(extra="allow")

    sample_every: int = Field(default=10, description="Sample a training loss point every N steps for the slope check.")
    milestone_steps: List[int] = Field(
        default_factory=lambda: [100, 500, 1000, 5000],
        description="Steps always included in the sampled curve, whatever sample_every is.",
    )
    max_slope: float = Field(
        default=0.0,
        description=(
            "Maximum allowed least-squares slope of the sampled loss curve. The check passes when the slope is "
            "below it, so a rising loss fails."
        ),
    )
    enforce: bool = Field(
        default=True, description="When false, the loss-curve check is record-only and does not fail the test."
    )


class MegatronConvergence(BaseModel):
    """Convergence check."""

    model_config = ConfigDict(extra="allow")

    target_metric: Literal["auto", "train_loss", "eval_loss"] = Field(
        default="auto",
        description=(
            "Metric tracked for convergence. 'auto' uses eval_loss when evaluation runs, otherwise training loss. "
            "Validation loss needs --eval-interval and --eval-iters in the training arguments and a validation "
            "split in the dataset blend."
        ),
    )
    target_value: float = Field(
        default=0.0,
        description="Loss at which the model counts as converged. Zero or negative disables the check (record-only).",
    )


class MegatronCheckpoint(BaseModel):
    """test_checkpoint: save and resume continuity. Primus only; Megatron-LM never runs it."""

    model_config = ConfigDict(extra="allow")

    enforce: bool = Field(
        default=False,
        description="When false, test_checkpoint is skipped. Set true to verify checkpoint save and resume.",
    )
    save_interval: int = Field(
        default=20,
        description=(
            "How often, in steps, a checkpoint is written during the save phase. The last one lands at "
            "floor(save_iters / save_interval) * save_interval."
        ),
    )
    save_iters: int = Field(
        default=21,
        description=(
            "Steps trained in the save phase. Keep it off an exact multiple of save_interval so the last "
            "checkpoint is not the final step."
        ),
    )
    resume_iters: int = Field(
        default=25,
        description="Steps trained in the resume phase, continuing from the last checkpoint. Must exceed the last "
        "checkpoint step.",
    )
    loss_rtol: float = Field(
        default=0.05,
        description=(
            "Relative tolerance for loss continuity: the first resumed step may not exceed the checkpoint-step "
            "loss by more than loss_rtol * max(abs(save_loss), 1e-9)."
        ),
    )
    checkpoint_dir: str = Field(
        default="",
        description=(
            "Distributed only: shared filesystem path for checkpoints, mounted at the same path on every node. "
            "Needed only when enforce is true. Empty derives it from log_dir; single-node Primus writes under "
            "<log_dir>/ckpt_primus."
        ),
        examples=["<changeme>"],
    )


class MegatronScalingBaseline(BaseModel):
    """Single-node reference used to compute scaling efficiency on distributed runs."""

    model_config = ConfigDict(extra="allow")

    tokens_per_sec_total: float = Field(
        default=0.0,
        description=(
            "Total tokens per second from a prior single-node run (tokens/GPU/s times GPUs per node). Zero "
            "disables the metric (record-only)."
        ),
    )
    num_nodes: int = Field(
        default=1, description="Number of nodes that produced tokens_per_sec_total. 1 for a single-node baseline."
    )


class MegatronSweep(BaseModel):
    """Which (micro-batch, global-batch, precision) cells to run."""

    model_config = ConfigDict(extra="allow")

    combinations: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Sweep cells. Each key must be MBS=<micro_batch_size>,GBS=<global_batch_size>,PRECISION=<precision>; "
            "the suite parses those three values from the key, so do not repeat them in the body. The body is "
            "free-form and overlays train_params for that cell, for example training_iterations, "
            "tensor_parallelism or pipeline_parallelism. The key is also the threshold cell key."
        ),
        examples=[{"MBS=4,GBS=128,PRECISION=BF16": {"training_iterations": "20"}}],
    )
    runs: List[str] = Field(
        default_factory=list,
        description=(
            "Ordered combination keys to execute. Required and non-empty when combinations is non-empty, and "
            "every entry must be a key of combinations. With sweep omitted or combinations empty, one implicit "
            "'default' cell runs from train_params, and its threshold cell is the literal key 'default'."
        ),
        examples=[["MBS=4,GBS=128,PRECISION=BF16"]],
    )


class MegatronConfigFile(BaseModel):
    """Schema for a whole Megatron config file; its keys sit at the root of the file."""

    model_config = ConfigDict(extra="allow")

    gpu_name: str = Field(
        description=(
            "GPU SKU, used for logging and the Primus YAML path (examples/megatron/configs/<gpu_name>/). Loaded "
            "uppercase; it must be MI300X, MI325X or MI355X. mi3xx templates ship <changeme> until you choose "
            "MI300X or MI325X."
        ),
        examples=["MI355X"],
    )
    gpus_per_node: int = Field(
        default=8,
        ge=1,
        description="GPUs on each node. World size and tokens/s totals are nnodes * gpus_per_node.",
    )
    enforce_thresholds: bool = Field(
        default=True,
        description="When false, threshold checks in test_metric log results but do not fail the test.",
    )
    threshold_json: str = Field(
        default="",
        description=(
            "Companion threshold file, looked up beside the config file; empty auto-discovers the sole "
            "*threshold.json sibling. Thresholds are SKU-specific, so mi3xx templates ship <changeme> until you "
            "point it at the mi300x_* or mi325x_* file. Its cell keys must match the sweep cells exactly."
        ),
        examples=["mi355x_megatron_llama-3.1-8b_single_threshold.json"],
    )
    verify_network_errors: str = Field(
        default="False",
        description=(
            "When 'True' (matched case-insensitively), distributed runs compare RDMA and ethtool error counters "
            "before and after training and fail if any error counter increased."
        ),
        examples=["False", "True"],
    )
    paths: MegatronPaths = Field(description="Host paths used by the job.")
    container: MegatronContainer = Field(description="The per-node training container.")
    train_params: MegatronTrainParams = Field(description="Model and training knobs.")
    sweep: MegatronSweep = Field(default_factory=MegatronSweep, description="The sweep cells to run.")
    smoke: MegatronSmoke = Field(default_factory=MegatronSmoke, description="Smoke test settings.")
    loss_curve: MegatronLossCurve = Field(default_factory=MegatronLossCurve, description="Loss-curve slope check.")
    convergence: MegatronConvergence = Field(default_factory=MegatronConvergence, description="Convergence check.")
    checkpoint: MegatronCheckpoint = Field(
        default_factory=MegatronCheckpoint, description="Checkpoint save and resume test (Primus only)."
    )
    scaling_baseline: MegatronScalingBaseline = Field(
        default_factory=MegatronScalingBaseline,
        description="Single-node reference for scaling efficiency; distributed configs only.",
    )
