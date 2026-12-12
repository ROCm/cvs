"""
Pydantic schemas for ALL benchmark results AND configuration files.

This is the single source of truth for:
- Result data structures (parsed benchmark output)
- Configuration file schemas (validated before running benchmarks)

All parsers produce instances of these models.
Config validation happens early to fail fast with clear errors.

Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Dict, Generic, List, Literal, Optional, TypeVar, Union
import json
import logging
import math
import re
import warnings

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PositiveInt,
    StrictBool,
    StrictInt,
    ValidationError,
    create_model,
    field_validator,
    model_serializer,
    model_validator,
)

from cvs.lib.utils.placeholders import find_placeholders, is_placeholder


# =============================================================================
# Common Types
# =============================================================================


class ParseStatus(Enum):
    """Status of a parse operation."""

    SUCCESS = "success"
    PARTIAL = "partial"  # Some results parsed, some failed
    FAILED = "failed"
    NO_DATA = "no_data"  # No data to parse (e.g., TraceLens skipped, Chrome traces disabled)


T = TypeVar('T', bound=BaseModel)


@dataclass
class ParseResult(Generic[T]):
    """
    Generic result container for all parsers.

    Contains validated Pydantic models plus any warnings/errors.
    """

    status: ParseStatus
    results: List[T] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status == ParseStatus.SUCCESS

    @property
    def has_results(self) -> bool:
        return len(self.results) > 0


# =============================================================================
# Aorta / TraceLens Schemas
# =============================================================================


class AortaTraceMetrics(BaseModel):
    """
    Per-rank metrics extracted from PyTorch profiler traces.

    Represents a single GPU's performance during distributed training.
    """

    model_config = ConfigDict(frozen=True)

    # Identification
    rank: int = Field(ge=0, description="Global rank ID")
    node: Optional[str] = Field(default=None, description="Node hostname")
    local_rank: Optional[int] = Field(default=None, ge=0, description="Local rank on node")

    # Timing metrics (in microseconds for precision)
    total_time_us: float = Field(ge=0, description="Total iteration time")
    compute_time_us: float = Field(ge=0, description="Time spent in compute kernels")
    communication_time_us: float = Field(ge=0, description="Time spent in NCCL/communication")
    memory_time_us: Optional[float] = Field(default=None, ge=0, description="Time in memory operations")
    idle_time_us: Optional[float] = Field(default=None, ge=0, description="Idle/wait time")

    # Memory metrics
    peak_memory_gb: Optional[float] = Field(default=None, ge=0, description="Peak GPU memory usage")
    allocated_memory_gb: Optional[float] = Field(default=None, ge=0, description="Allocated GPU memory")

    # Kernel counts
    compute_kernel_count: Optional[int] = Field(default=None, ge=0, description="Number of compute kernels")
    comm_kernel_count: Optional[int] = Field(default=None, ge=0, description="Number of NCCL kernels")

    @field_validator('total_time_us', 'compute_time_us', 'communication_time_us')
    @classmethod
    def validate_not_nan(cls, v: float, info) -> float:
        """Ensure timing values are not NaN or Inf."""
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f'{info.field_name} cannot be NaN or Inf')
        return v

    @property
    def compute_ratio(self) -> float:
        """Fraction of time spent in compute (vs communication)."""
        if self.total_time_us > 0:
            return self.compute_time_us / self.total_time_us
        return 0.0

    @property
    def comm_ratio(self) -> float:
        """Fraction of time spent in communication."""
        if self.total_time_us > 0:
            return self.communication_time_us / self.total_time_us
        return 0.0

    @property
    def compute_comm_overlap(self) -> float:
        """
        Estimated compute-communication overlap.

        If compute + comm > total, there's overlap.
        Returns fraction of comm time that overlaps with compute.
        """
        if self.communication_time_us <= 0:
            return 0.0

        overlap_time = (self.compute_time_us + self.communication_time_us) - self.total_time_us
        overlap_time = max(0, overlap_time)  # Can't have negative overlap

        return overlap_time / self.communication_time_us


class AortaBenchmarkResult(BaseModel):
    """
    Aggregated Aorta benchmark results across all ranks.

    Computed from individual AortaTraceMetrics.
    """

    model_config = ConfigDict(frozen=True)

    # Cluster configuration
    num_nodes: int = Field(gt=0, description="Number of nodes")
    gpus_per_node: int = Field(gt=0, description="GPUs per node")
    total_gpus: int = Field(gt=0, description="Total GPU count")

    # Aggregated timing (mean across ranks, in microseconds)
    avg_iteration_time_us: float = Field(ge=0, description="Mean iteration time")
    std_iteration_time_us: float = Field(ge=0, description="Std dev of iteration time")
    min_iteration_time_us: float = Field(ge=0, description="Minimum iteration time")
    max_iteration_time_us: float = Field(ge=0, description="Maximum iteration time")

    # Aggregated ratios
    avg_compute_ratio: float = Field(ge=0, le=1, description="Mean compute ratio")
    avg_comm_ratio: float = Field(ge=0, le=1, description="Mean communication ratio")
    avg_overlap_ratio: float = Field(ge=0, le=1, description="Mean overlap ratio")

    # Throughput (if available)
    samples_per_second: Optional[float] = Field(default=None, ge=0)
    tokens_per_second: Optional[float] = Field(default=None, ge=0)

    # Per-rank metrics
    per_rank_metrics: List[AortaTraceMetrics] = Field(default_factory=list)

    # Metadata
    nccl_channels: Optional[int] = Field(default=None)
    compute_channels: Optional[int] = Field(default=None)
    rccl_branch: Optional[str] = Field(default=None)

    @property
    def avg_iteration_time_ms(self) -> float:
        """Mean iteration time in milliseconds."""
        return self.avg_iteration_time_us / 1000.0

    @classmethod
    def from_rank_metrics(
        cls, metrics: List[AortaTraceMetrics], num_nodes: int, gpus_per_node: int, **kwargs
    ) -> "AortaBenchmarkResult":
        """
        Aggregate individual rank metrics into a benchmark result.

        Args:
            metrics: List of per-rank metrics
            num_nodes: Number of nodes in cluster
            gpus_per_node: GPUs per node
            **kwargs: Additional metadata fields

        Returns:
            Aggregated benchmark result
        """
        if not metrics:
            raise ValueError("Cannot aggregate empty metrics list")

        import statistics

        times = [m.total_time_us for m in metrics]
        compute_ratios = [m.compute_ratio for m in metrics]
        comm_ratios = [m.comm_ratio for m in metrics]
        overlap_ratios = [m.compute_comm_overlap for m in metrics]

        return cls(
            num_nodes=num_nodes,
            gpus_per_node=gpus_per_node,
            total_gpus=num_nodes * gpus_per_node,
            avg_iteration_time_us=statistics.mean(times),
            std_iteration_time_us=statistics.stdev(times) if len(times) > 1 else 0.0,
            min_iteration_time_us=min(times),
            max_iteration_time_us=max(times),
            avg_compute_ratio=statistics.mean(compute_ratios),
            avg_comm_ratio=statistics.mean(comm_ratios),
            avg_overlap_ratio=statistics.mean(overlap_ratios),
            per_rank_metrics=metrics,
            **kwargs,
        )


# =============================================================================
# RCCL Schemas (for future use - mirrors existing models/rccl.py patterns)
# =============================================================================

# Note: RCCL schemas already exist in models/rccl.py
# When porting RCCL tests to this architecture, we can either:
# 1. Move those schemas here
# 2. Re-export them from here
# 3. Keep them separate and import as needed


# =============================================================================
# Configuration File Schemas (Input Validation - Fail Fast)
# =============================================================================


class ClusterNodeConfig(BaseModel):
    """Schema for a single node entry in cluster.json node_dict."""

    model_config = ConfigDict(extra="allow")  # Allow extra fields like bmc_ip, rack_id

    vpc_ip: str = Field(description="VPC IP or hostname for inter-node communication")
    bmc_ip: Optional[str] = Field(default=None, description="BMC IP for out-of-band management")


class HeadNodeConfig(BaseModel):
    """Schema for head_node_dict in cluster.json."""

    model_config = ConfigDict(extra="allow")

    mgmt_ip: str = Field(description="Management IP of head node")


class RackConfig(BaseModel):
    """
    Schema for a single rack entry inside the 'racks' block of cluster.json.

    A rack groups compute trays (referenced via node_dict rack_id) and the
    switch trays physically associated with that rack.
    """

    model_config = ConfigDict(extra="allow")

    platform: Optional[str] = Field(default=None, description="ARC platform name, e.g. 'HeliosP' or 'HeliosR'")
    arc_controller: Optional[str] = Field(
        default=None,
        description="IP of the ARC controller node. Defaults to first sorted node_dict entry with matching rack_id.",
    )
    switch_trays: List[str] = Field(
        default_factory=list,
        description="IPs of switch trays in this rack",
    )
    rmc: Optional[str] = Field(default=None, description="IP of the Rack Management Controller")


class RacksBlock(BaseModel):
    """
    Schema for the top-level 'racks' field in cluster.json.

    Holds optional global switch credentials and one RackConfig entry per rack
    (keyed by rack ID, e.g. 'rack-01'). Extra keys (rack IDs) are accepted via
    extra='allow' and retrieved via get_racks().

    Switch credentials are fleet-wide (homogeneous across all racks). Per-rack
    overrides are not supported in the current exec path; add them to RackConfig
    when that need arises.
    """

    model_config = ConfigDict(extra="allow")

    switch_ssh_user: Optional[str] = Field(
        default=None,
        description="SSH username for all switch trays in every rack.",
    )
    switch_ssh_password: Optional[str] = Field(
        default=None,
        description="SSH password for all switch trays. Ignored when switch_ssh_key_file is set.",
    )
    switch_ssh_key_file: Optional[str] = Field(
        default=None,
        description="Path to SSH private key for all switch trays. Takes priority over switch_ssh_password when set.",
    )

    def get_racks(self) -> Dict[str, RackConfig]:
        """Return only the rack entries, excluding credential fields."""
        skip = {'switch_ssh_user', 'switch_ssh_password', 'switch_ssh_key_file'}
        result = {}
        for key, value in (self.__pydantic_extra__ or {}).items():
            if key not in skip and isinstance(value, dict):
                result[key] = RackConfig(**value)
        return result


class ClusterConfigFile(BaseModel):
    """
    Schema for cluster.json configuration file.

    Validates the cluster configuration before running benchmarks.
    Fails fast with clear error messages if required fields are missing.
    """

    model_config = ConfigDict(extra="allow")

    username: str = Field(description="SSH username for cluster nodes")
    priv_key_file: Optional[str] = Field(default=None, description="Path to SSH private key")
    password: Optional[str] = Field(default=None, description="SSH password (if not using key)")

    node_dict: Dict[str, ClusterNodeConfig] = Field(
        description="Dictionary mapping node hostname/IP to node configuration"
    )
    head_node_dict: Optional[HeadNodeConfig] = Field(default=None, description="Head node configuration")

    racks: Optional[RacksBlock] = Field(
        default=None,
        description=(
            "Rack topology block. Contains optional global switch credentials and one entry per rack "
            "(keyed by rack ID) listing switch_trays and platform."
        ),
    )
    rack_groups: Optional[RacksBlock] = Field(
        default=None,
        description="Deprecated alias for 'racks'. Use 'racks' instead.",
    )

    # Optional fields that may be present
    home_mount_dir_name: Optional[str] = Field(default="home")
    node_dir_name: Optional[str] = Field(default="root")

    @model_validator(mode='after')
    def validate_auth_method(self):
        """Ensure at least one authentication method is provided."""
        if not self.priv_key_file and not self.password:
            raise ValueError("Authentication required: provide either 'priv_key_file' or 'password' in cluster config")
        return self

    @model_validator(mode='after')
    def validate_nodes_exist(self):
        """Ensure at least one node is configured."""
        if not self.node_dict:
            raise ValueError("No nodes configured in 'node_dict' - at least one node is required")
        return self

    @model_validator(mode='after')
    def warn_rack_groups_deprecated(self):
        """Emit a deprecation warning when the old 'rack_groups' key is used."""
        import warnings

        if self.rack_groups is not None and self.racks is None:
            warnings.warn(
                "'rack_groups' in cluster.json is deprecated. Rename it to 'racks'.",
                DeprecationWarning,
                stacklevel=2,
            )
        return self

    def get_racks_block(self) -> Optional[RacksBlock]:
        """Return the active racks block, preferring 'racks' over the deprecated 'rack_groups'."""
        return self.racks if self.racks is not None else self.rack_groups

    @field_validator('username')
    @classmethod
    def validate_username_not_placeholder(cls, v: str) -> str:
        """Check that username is not still a placeholder."""
        if is_placeholder(v):
            raise ValueError(
                "Username contains a placeholder such as '<changeme>'. Please set a valid username in cluster config."
            )
        return v


# =============================================================================
# PyTorch XDit (WAN/Flux) Schemas
# =============================================================================


class PytorchXditDistributedNcclExamples(BaseModel):
    """Documentation-only example values shipped beside ``<changeme>`` in sample JSON."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    example_nccl_ib_hca: Optional[str] = Field(
        default=None,
        alias="_example_nccl_ib_hca",
        description="Documentation only: example nccl_ib_hca value for this cluster",
    )
    example_nccl_socket_ifname: Optional[str] = Field(
        default=None,
        alias="_example_nccl_socket_ifname",
        description="Documentation only: example nccl_socket_ifname value",
    )
    example_gloo_socket_ifname: Optional[str] = Field(
        default=None,
        alias="_example_gloo_socket_ifname",
        description="Documentation only: example gloo_socket_ifname value",
    )


class PytorchXditContainerConfig(BaseModel):
    """Schema for container_config section in pytorch-xdit configs."""

    model_config = ConfigDict(extra="allow")

    device_list: List[str] = Field(
        default=["/dev/dri", "/dev/kfd"], description="List of device paths to mount in container"
    )
    volume_dict: Dict[str, str] = Field(default_factory=dict, description="Host:container volume mount mappings")
    env_dict: Dict[str, str] = Field(default_factory=dict, description="Environment variables for container")


class PytorchXditExpectedResults(BaseModel):
    """Schema for expected_results in pytorch-xdit WAN benchmark params."""

    model_config = ConfigDict(extra="forbid")

    max_avg_total_time_s: Optional[float] = Field(
        default=None,
        gt=0,
        description="Maximum acceptable average total_time in seconds (native/packaged Wan)",
    )
    max_avg_pipe_time_s: Optional[float] = Field(
        default=None,
        gt=0,
        description="Maximum acceptable average pipe_time in seconds (xFuser Wan I2V)",
    )
    min_clip_score: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        description="Minimum CLIPScore (cosine similarity x 100) for saved FLUX images",
    )
    min_mean_frame_clip_score: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        description=("Minimum mean frame CLIPScore (cosine similarity x 100) across frames sampled from a WAN MP4"),
    )

    @model_validator(mode="after")
    def validate_threshold_present(self) -> "PytorchXditExpectedResults":
        if self.max_avg_total_time_s is None and self.max_avg_pipe_time_s is None:
            raise ValueError("expected_results entry must include max_avg_total_time_s and/or max_avg_pipe_time_s")
        return self


class PytorchXditWan22Benchmarks(BaseModel):
    """Schema for wan22_i2v_a14b benchmark parameters."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(description="Text prompt for image-to-video generation")
    model_format: Optional[str] = Field(
        default=None,
        description=(
            "WAN checkpoint layout override: native (Wan2.2-I2V-A14B) or diffusers "
            "(Wan2.2-I2V-A14B-Diffusers). Auto-inferred from model_repo or model_index.json when omitted."
        ),
    )
    size: str = Field(default="720*1280", pattern=r"^\d+\*\d+$", description="Video resolution (format: height*width)")
    frame_num: int = Field(default=81, ge=1, description="Number of frames to generate")
    num_benchmark_steps: int = Field(default=5, ge=1, description="Number of benchmark iterations to run")
    num_inference_steps: Optional[int] = Field(
        default=None,
        ge=1,
        description="Diffusers denoising steps for /app/Wan/run.py (defaults to 40 when omitted).",
    )
    seed: Optional[int] = Field(
        default=None,
        description="Random seed for Diffusers Wan runs (defaults to 42 when omitted).",
    )
    wan_diffusers_run_script: Optional[str] = Field(
        default=None,
        description=(
            "In-container Diffusers Wan launcher script. Defaults to /app/Wan/run.py "
            "(shipped in amdsiloai/pytorch-xdit and rocm/pytorch-xdit benchmark images)."
        ),
    )
    wan_diffusers_i2v_image: Optional[str] = Field(
        default=None,
        description=(
            "In-container input image for Diffusers Wan I2V. Omit or set 'auto' to generate a "
            "placeholder JPEG in-container; otherwise bind-mount the host file via volume_dict."
        ),
    )
    wan_xfuser_auto_input_image: Optional[bool] = Field(
        default=None,
        description=(
            "Generate a synthetic I2V input JPEG inside the container for xFuser runs. "
            "Defaults to true when no host image is bind-mounted."
        ),
    )
    wan_xfuser_install_video_deps: bool = Field(
        default=True,
        description="Run pip install imageio imageio-ffmpeg before xFuser video export.",
    )
    wan_diffusers_launcher: Optional[str] = Field(
        default=None,
        description=(
            "Diffusers Wan launcher: packaged (/app/Wan/run.py in pytorch-xdit images) or "
            "xfuser_example (mount cvs .../scripts/wan_i2v_example.py for ufb-private)."
        ),
    )
    warmup_steps: Optional[int] = Field(
        default=None,
        ge=0,
        description="Warmup iterations for xfuser_example launcher (defaults to 1).",
    )
    wan_xfuser_output_type: Optional[str] = Field(
        default=None,
        description="xFuser output_type for xfuser_example (defaults to pil for ufb-private video export).",
    )
    wan_xfuser_model: Optional[str] = Field(
        default=None,
        description="xFuser registry model name. Wan2.1-T2V selects the text-to-video launcher and skips the input image.",
    )
    guidance_scale: Optional[float] = Field(
        default=None,
        gt=0,
        description="Classifier-free guidance scale for WAN text-to-video.",
    )
    flow_shift: Optional[float] = Field(
        default=None,
        description="Scheduler flow shift for WAN text-to-video.",
    )
    attention_backend: Optional[str] = Field(
        default=None,
        description="xFuser attention backend for WAN text-to-video, such as AITER.",
    )
    cross_attention_backend: Optional[str] = Field(
        default=None,
        description="xFuser cross-attention backend for WAN text-to-video.",
    )
    wan_diffusers_save_video_path: Optional[str] = Field(
        default=None,
        description="In-container MP4 path for xfuser_example (default /outputs/results/video_i2v.mp4).",
    )
    wan_diffusers_timing_json_path: Optional[str] = Field(
        default=None,
        description="In-container timing JSON path for xfuser_example (default results/timing.json).",
    )
    wan_diffusers_video_fps: Optional[int] = Field(
        default=None,
        ge=1,
        description="FPS passed to export_to_video for xfuser_example (defaults to 16).",
    )
    require_video_artifact: bool = Field(
        default=True,
        description="Require video.mp4 under the output dir when parsing results.",
    )
    clip_model: Optional[str] = Field(
        default=None,
        description=(
            "CLIP model id or local path used to score sampled WAN video frames. "
            "Defaults to openai/clip-vit-base-patch32 when omitted."
        ),
    )
    fid_nfe_steps: Optional[List[int]] = Field(
        default=None,
        description="Sampling step counts for an optional FID vs NFE curve. Omit to skip test_fid_curve.",
    )
    fid_samples: Optional[int] = Field(
        default=None,
        ge=2,
        description="Images or videos to save at each fid_nfe_steps value. The sweep stops early so the benchmark command stays inside its timeout.",
    )
    fid_reference_dir: Optional[str] = Field(
        default=None,
        description=(
            "Optional in-container directory of real images for the FID reference set. When it is missing "
            "or has fewer than two images, the highest step-count samples from the run are used."
        ),
    )
    fid_inception_path: Optional[str] = Field(
        default=None,
        description="Local Inception-v3 checkpoint. The FID test does not download weights.",
    )
    fid_sampler: Optional[str] = Field(
        default=None,
        description="Sampler name drawn as its own FID series. Omit for a single line labeled by the model.",
    )
    clip_sample_frames: Optional[int] = Field(
        default=None,
        ge=1,
        description="Frames uniformly sampled from the WAN MP4 for CLIPScore. Defaults to 8 when omitted.",
    )
    compile: bool = Field(default=True, description="Whether to use torch.compile for optimization")
    torchrun_nproc: int = Field(default=8, ge=1, description="Number of processes for torchrun (usually num GPUs)")
    ulysses_size: int = Field(default=8, ge=1, description="Ulysses parallelism degree")
    ring_size: int = Field(default=1, ge=1, description="Ring parallelism degree")
    expected_results: Optional[Dict[str, PytorchXditExpectedResults]] = Field(
        default=None,
        description="Legacy inline thresholds by GPU type (auto, mi300x, mi355, etc.)",
    )

    @field_validator('expected_results')
    @classmethod
    def validate_has_auto_or_specific(
        cls, v: Optional[Dict[str, PytorchXditExpectedResults]]
    ) -> Optional[Dict[str, PytorchXditExpectedResults]]:
        """Ensure either 'auto' or a specific GPU type is present when embedded thresholds are used."""
        if v is None:
            return v
        if not v:
            raise ValueError("expected_results must contain at least one GPU type threshold")
        if 'auto' not in v and not any(k in v for k in ['mi300x', 'mi325', 'mi350', 'mi355']):
            raise ValueError("expected_results must contain either 'auto' or a specific GPU type (mi300x, mi325, etc.)")
        return v


class PytorchXditFluxExpectedResults(BaseModel):
    """Schema for expected_results in Flux benchmark params."""

    model_config = ConfigDict(extra="forbid")

    max_avg_pipe_time_s: float = Field(gt=0, description="Maximum acceptable average pipe_time in seconds")
    min_clip_score: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        description="Minimum CLIPScore (cosine similarity x 100) for saved FLUX images",
    )


class PytorchXditFlux1DevBenchmarks(BaseModel):
    """Schema for flux1_dev_t2i benchmark parameters."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(description="Text prompt for text-to-image generation")
    seed: int = Field(default=42, description="Random seed for reproducibility")
    num_inference_steps: int = Field(default=25, ge=1, description="Number of denoising steps")
    max_sequence_length: int = Field(default=256, ge=1, description="Maximum sequence length for text encoder")
    model_type: Optional[str] = Field(
        default=None,
        description=(
            "FLUX model family override (flux2 for FLUX.2-dev, flux_kontext for FLUX.1-Kontext). "
            "Auto-inferred from model_repo or model_index.json when omitted."
        ),
    )
    guidance_scale: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Classifier-free guidance scale for the FLUX launcher. Defaults to 4.0 for FLUX.2-dev "
            "and 2.5 for FLUX.1-Kontext when omitted; not passed for FLUX.1-dev."
        ),
    )
    no_use_resolution_binning: bool = Field(default=True, description="Disable resolution binning")
    warmup_steps: int = Field(default=1, ge=0, description="Number of warmup steps before benchmarking")
    warmup_calls: int = Field(default=5, ge=0, description="Number of warmup calls")
    num_repetitions: int = Field(default=25, ge=1, description="Number of benchmark repetitions")
    height: int = Field(default=1024, ge=1, description="Output image height in pixels")
    width: int = Field(default=1024, ge=1, description="Output image width in pixels")
    ulysses_degree: int = Field(default=8, ge=1, description="Ulysses parallelism degree")
    ring_degree: int = Field(default=1, ge=1, description="Ring parallelism degree")
    pipefusion_parallel_degree: int = Field(
        default=1, ge=1, description="PipeFusion pipeline-parallel degree (multi-node)"
    )
    tensor_parallel_degree: int = Field(default=1, ge=1, description="Tensor-parallel degree (1 = disabled)")
    data_parallel_degree: int = Field(default=1, ge=1, description="Data-parallel degree (1 = disabled)")
    use_torch_compile: bool = Field(default=True, description="Whether to use torch.compile for optimization")
    torchrun_nproc: int = Field(default=8, ge=1, description="Number of processes for torchrun (usually num GPUs)")
    clip_model: Optional[str] = Field(
        default=None,
        description=(
            "CLIP model id or local path used to score saved FLUX images. "
            "Defaults to openai/clip-vit-base-patch32, the CLIPScore paper model, when omitted."
        ),
    )
    fid_nfe_steps: Optional[List[int]] = Field(
        default=None,
        description="Sampling step counts for an optional FID vs NFE curve. Omit to skip test_fid_curve.",
    )
    fid_samples: Optional[int] = Field(
        default=None,
        ge=2,
        description="Images or videos to save at each fid_nfe_steps value. The sweep stops early so the benchmark command stays inside its timeout.",
    )
    fid_reference_dir: Optional[str] = Field(
        default=None,
        description=(
            "Optional in-container directory of real images for the FID reference set. When it is missing "
            "or has fewer than two images, the highest step-count samples from the run are used."
        ),
    )
    fid_inception_path: Optional[str] = Field(
        default=None,
        description="Local Inception-v3 checkpoint. The FID test does not download weights.",
    )
    fid_sampler: Optional[str] = Field(
        default=None,
        description="Sampler name drawn as its own FID series. Omit for a single line labeled by the model.",
    )
    expected_results: Optional[Dict[str, PytorchXditFluxExpectedResults]] = Field(
        default=None,
        description="Legacy inline thresholds by GPU type (auto, mi300x, mi355, etc.)",
    )

    @field_validator('expected_results')
    @classmethod
    def validate_has_auto_or_specific(
        cls, v: Optional[Dict[str, PytorchXditFluxExpectedResults]]
    ) -> Optional[Dict[str, PytorchXditFluxExpectedResults]]:
        """Ensure either 'auto' or a specific GPU type is present when embedded thresholds are used."""
        if v is None:
            return v
        if not v:
            raise ValueError("expected_results must contain at least one GPU type threshold")
        if 'auto' not in v and not any(k in v for k in ['mi300x', 'mi325', 'mi350', 'mi355']):
            raise ValueError("expected_results must contain either 'auto' or a specific GPU type (mi300x, mi325, etc.)")
        return v


class PytorchXditBenchmarkParams(BaseModel):
    """Schema for benchmark_params section in pytorch-xdit configs."""

    model_config = ConfigDict(extra="forbid")

    wan22_i2v_a14b: Optional[PytorchXditWan22Benchmarks] = Field(
        default=None, description="WAN 2.2 image-to-video A14B benchmark parameters"
    )
    flux1_dev_t2i: Optional[PytorchXditFlux1DevBenchmarks] = Field(
        default=None, description="FLUX.1-dev text-to-image benchmark parameters"
    )


class PytorchXditWanConfigFile(BaseModel):
    """
    Schema for PyTorch XDit WAN microbenchmark configuration file.

    Validates WAN inference config structure and provides fail-fast validation.

    Usage:
        with open("mi300x_wan22_i2v_a14b.json") as f:
            raw = json.load(f)
        config = PytorchXditWanConfigFile.model_validate(raw)
    """

    model_config = ConfigDict(extra="forbid")

    config: 'PytorchXditWanConfig' = Field(description="Main configuration section")
    benchmark_params: PytorchXditBenchmarkParams = Field(description="Benchmark parameters section")

    @model_validator(mode='after')
    def validate_benchmark_present(self):
        """Ensure at least one benchmark is configured."""
        if not self.benchmark_params.wan22_i2v_a14b:
            raise ValueError("No benchmarks configured in 'benchmark_params' - at least wan22_i2v_a14b is required")
        if not self.benchmark_params.wan22_i2v_a14b.expected_results:
            raise ValueError("legacy WAN configs must include benchmark_params.wan22_i2v_a14b.expected_results")
        return self

    @model_validator(mode='after')
    def validate_distributed_parallelism(self):
        """When nnodes >= 2, ensure xDiT parallel degrees match nnodes × torchrun_nproc."""
        wan = self.benchmark_params.wan22_i2v_a14b
        nnodes = self.config.nnodes
        if not wan or not nnodes or nnodes < 2:
            return self

        world_size = nnodes * wan.torchrun_nproc
        product = wan.ulysses_size * wan.ring_size
        if product != world_size:
            raise ValueError(
                f"Parallel degree product {product} != world_size {world_size} "
                f"(nnodes={nnodes} × torchrun_nproc={wan.torchrun_nproc}). "
                f"Adjust ulysses_size and ring_size."
            )
        return self


class PytorchXditWanConfig(PytorchXditDistributedNcclExamples):
    """Schema for config section in pytorch-xdit WAN configs."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    container_image: str = Field(
        default="amdsiloai/pytorch-xdit:v25.11.2", description="Docker image for pytorch-xdit container"
    )
    container_name: str = Field(default="wan22-benchmark", description="Name for the Docker container")
    hf_token_file: str = Field(
        default="",
        description=(
            "Optional path to Hugging Face token file. "
            "Not required when using a pre-staged local model path (recommended) or pre-cached HF snapshots (offline)."
        ),
    )
    hf_home: str = Field(description="Host directory for Hugging Face cache (mounted to /hf_home)")
    output_base_dir: str = Field(description="Host base directory for benchmark outputs")
    model_repo: str = Field(
        default="Wan-AI/Wan2.2-I2V-A14B",
        description=(
            "Model identifier. Prefer an explicit local filesystem path (e.g., /models/Wan-AI/Wan2.2-I2V-A14B) "
            "to avoid any runtime downloads. For backward compatibility, a Hugging Face repo id may be used only if "
            "the snapshot is already cached under hf_home."
        ),
    )
    model_rev: str = Field(
        default="206a9ee1b7bfaaf8f7e4d81335650533490646a3",
        description="Model revision (commit hash). Ignored if model_repo is an explicit local filesystem path.",
    )
    nnodes: Optional[int] = Field(
        default=None,
        ge=1,
        description="Distributed node count for unified multi-node torchrun (omit for single-node / scale-out)",
    )
    server_node_list: Optional[List[str]] = Field(
        default=None,
        description="Ordered server nodes for distributed job; defaults to all cluster nodes",
    )
    master_addr: str = Field(
        default="",
        description="Rank-0 rendezvous address; empty means first server node at runtime",
    )
    master_port: int = Field(
        default=29500,
        ge=1,
        le=65535,
        description="Rank-0 rendezvous port for distributed torchrun",
    )
    nccl_ib_hca: str = Field(
        default="",
        description="NCCL_IB_HCA for multi-node ROCm/NCCL (e.g. rdma0,...,rdma7)",
    )
    nccl_socket_ifname: str = Field(
        default="",
        description="NCCL_SOCKET_IFNAME for multi-node jobs",
    )
    gloo_socket_ifname: str = Field(
        default="",
        description="GLOO_SOCKET_IFNAME for multi-node jobs",
    )
    nccl_ib_gid_index: int = Field(
        default=1,
        ge=0,
        description="NCCL_IB_GID_INDEX for IB/RoCE",
    )
    nccl_debug: str = Field(
        default="INFO",
        description="NCCL_DEBUG level (ERROR, INFO, WARN, ...)",
    )
    container_config: PytorchXditContainerConfig = Field(
        default_factory=PytorchXditContainerConfig, description="Container device/volume/env configuration"
    )

    @field_validator('hf_token_file', 'hf_home', 'output_base_dir')
    @classmethod
    def validate_path_not_placeholder(cls, v: str, info) -> str:
        """Check that paths are not still placeholders."""
        if not v:
            return v
        if is_placeholder(v):
            raise ValueError(
                f"{info.field_name} contains a placeholder such as '<changeme>'. Please set a valid path in config."
            )
        return v


class PytorchXditFluxConfigFile(BaseModel):
    """
    Schema for PyTorch XDit Flux microbenchmark configuration file.

    Validates Flux inference config structure and provides fail-fast validation.

    Usage:
        with open("mi300x_flux1_dev_t2i.json") as f:
            raw = json.load(f)
        config = PytorchXditFluxConfigFile.model_validate(raw)
    """

    model_config = ConfigDict(extra="forbid")

    config: 'PytorchXditFluxConfig' = Field(description="Main configuration section")
    benchmark_params: PytorchXditBenchmarkParams = Field(description="Benchmark parameters section")

    @model_validator(mode='after')
    def validate_benchmark_present(self):
        """Ensure at least one benchmark is configured."""
        if not self.benchmark_params.flux1_dev_t2i:
            raise ValueError("No benchmarks configured in 'benchmark_params' - at least flux1_dev_t2i is required")
        if not self.benchmark_params.flux1_dev_t2i.expected_results:
            raise ValueError("legacy FLUX configs must include benchmark_params.flux1_dev_t2i.expected_results")
        return self

    @model_validator(mode='after')
    def validate_distributed_parallelism(self):
        """When nnodes >= 2, ensure xDiT parallel degrees match nnodes × torchrun_nproc."""
        flux = self.benchmark_params.flux1_dev_t2i
        nnodes = self.config.nnodes
        if not flux or not nnodes or nnodes < 2:
            return self

        world_size = nnodes * flux.torchrun_nproc
        product = (
            flux.ulysses_degree
            * flux.ring_degree
            * flux.pipefusion_parallel_degree
            * flux.tensor_parallel_degree
            * flux.data_parallel_degree
        )
        if product != world_size:
            raise ValueError(
                f"Parallel degree product {product} != world_size {world_size} "
                f"(nnodes={nnodes} × torchrun_nproc={flux.torchrun_nproc}). "
                f"Adjust ulysses/ring/pipefusion/tensor_parallel/data_parallel."
            )
        return self


class PytorchXditFluxConfig(PytorchXditDistributedNcclExamples):
    """Schema for config section in pytorch-xdit Flux configs."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    container_image: str = Field(
        default="amdsiloai/pytorch-xdit:v25.11.2", description="Docker image for pytorch-xdit container"
    )
    container_name: str = Field(default="flux-benchmark", description="Name for the Docker container")
    hf_token_file: str = Field(
        default="",
        description=(
            "Optional path to Hugging Face token file. "
            "Not required when using a pre-staged local model path (recommended) or pre-cached HF snapshots (offline)."
        ),
    )
    hf_home: str = Field(description="Host directory for Hugging Face cache (mounted to /hf_home)")
    output_base_dir: str = Field(description="Host base directory for benchmark outputs")
    model_repo: str = Field(
        default="black-forest-labs/FLUX.1-dev",
        description=(
            "Model identifier. Prefer an explicit local filesystem path (e.g., /models/black-forest-labs/FLUX.1-dev) "
            "to avoid any runtime downloads. For backward compatibility, a Hugging Face repo id may be used only if "
            "the snapshot is already cached under hf_home."
        ),
    )
    model_rev: str = Field(
        default="",
        description=(
            "Model revision (commit hash). Empty means use any available cached snapshot under hf_home. "
            "Ignored if model_repo is an explicit local filesystem path."
        ),
    )
    nnodes: Optional[int] = Field(
        default=None,
        ge=1,
        description="Distributed node count for unified multi-node torchrun (omit for single-node / scale-out)",
    )
    server_node_list: Optional[List[str]] = Field(
        default=None,
        description="Ordered server nodes for distributed job; defaults to all cluster nodes",
    )
    master_addr: str = Field(
        default="",
        description="Rank-0 rendezvous address; empty means first server node at runtime",
    )
    master_port: int = Field(
        default=29500,
        ge=1,
        le=65535,
        description="Rank-0 rendezvous port for distributed torchrun",
    )
    nccl_ib_hca: str = Field(
        default="",
        description="NCCL_IB_HCA for multi-node ROCm/NCCL (e.g. rdma0,...,rdma7)",
    )
    nccl_socket_ifname: str = Field(
        default="",
        description="NCCL_SOCKET_IFNAME for multi-node jobs",
    )
    gloo_socket_ifname: str = Field(
        default="",
        description="GLOO_SOCKET_IFNAME for multi-node jobs",
    )
    nccl_ib_gid_index: int = Field(
        default=1,
        ge=0,
        description="NCCL_IB_GID_INDEX for IB/RoCE",
    )
    nccl_debug: str = Field(
        default="INFO",
        description="NCCL_DEBUG level (ERROR, INFO, WARN, ...)",
    )
    container_config: PytorchXditContainerConfig = Field(
        default_factory=PytorchXditContainerConfig, description="Container device/volume/env configuration"
    )

    @field_validator('hf_token_file', 'hf_home', 'output_base_dir')
    @classmethod
    def validate_path_not_placeholder(cls, v: str, info) -> str:
        """Check that paths are not still placeholders."""
        if not v:
            return v
        if is_placeholder(v):
            raise ValueError(
                f"{info.field_name} contains a placeholder such as '<changeme>'. Please set a valid path in config."
            )
        return v


class PytorchXditUnifiedPaths(BaseModel):
    """Host path block for unified xDiT configs."""

    model_config = ConfigDict(extra="forbid")

    shared_fs: str = Field(description="Cluster-visible home or scratch root")
    models_dir: str = Field(description="Host Hugging Face cache or staged model directory")
    log_dir: str = Field(description="Host directory for benchmark outputs and logs")
    hf_token_file: str = Field(default="", description="Optional Hugging Face token file on the host")


class PytorchXditUnifiedModel(BaseModel):
    """Model identifier for unified xDiT configs."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Hugging Face repo id or absolute on-disk model path")
    remote: int = Field(
        default=0,
        ge=0,
        le=1,
        description="0 = offline/local cache only; 1 = allow runtime Hugging Face snapshot download",
    )


class PytorchXditUnifiedRuntime(BaseModel):
    """Docker runtime block for unified xDiT configs."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="docker", description="Container runtime name")
    args: Dict[str, Any] = Field(default_factory=dict, description="Runtime-specific launch arguments")


class PytorchXditUnifiedContainer(BaseModel):
    """Container block for unified xDiT configs."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    lifetime: str = Field(default="per_run", description="Container lifetime policy")
    name: str = Field(description="Docker container name")
    image: str = Field(description="Docker image for the benchmark container")
    env: Dict[str, str] = Field(default_factory=dict, description="Environment variables for docker run")
    runtime: PytorchXditUnifiedRuntime = Field(description="Container runtime definition")
    image_example: Optional[str] = Field(
        default=None,
        alias="_image_example",
        description="Documentation only: example container image",
    )
    image_comment: Optional[str] = Field(
        default=None,
        alias="_image_comment",
        description="Documentation only: model the container image must support",
    )


class PytorchXditUnifiedParams(BaseModel):
    """Benchmark parameters for unified xDiT configs (thresholds live in threshold_json)."""

    model_config = ConfigDict(extra="forbid")

    wan22_i2v_a14b: Optional[PytorchXditWan22Benchmarks] = Field(
        default=None, description="WAN 2.2 image-to-video A14B benchmark parameters"
    )
    flux1_dev_t2i: Optional[PytorchXditFlux1DevBenchmarks] = Field(
        default=None, description="FLUX text-to-image benchmark parameters"
    )


class PytorchXditUnifiedInference(BaseModel):
    """Optional legacy/runtime fields carried beside unified top-level keys."""

    model_config = ConfigDict(extra="allow")

    model_rev: str = Field(
        default="",
        description="Model revision (commit hash) when model.id is a Hugging Face repo id",
    )


class PytorchXditServerParams(BaseModel):
    """SGLang-style server block used by packaged xDiT configs."""

    model_config = ConfigDict(extra="allow")

    backend: str = Field(default="xdit", description="Inference backend identifier")
    nnodes: Any = Field(default="1", description="Participating node count")
    log_level: str = Field(default="info", description="Server log level")
    model: str = Field(description="Hugging Face repo id or absolute on-disk model path")
    benchmark_serv_node: Optional[str] = Field(
        default=None,
        description="Unused. Single jobs run on every cluster node; distributed uses the first cluster node.",
    )
    server_node_list: Optional[List[str]] = Field(
        default=None,
        description="Unused. Distributed jobs take the first nnodes hosts from the cluster.",
    )
    master_addr: str = Field(
        default="",
        description="torchrun rendezvous address. Empty probes the first address on the rank-0 node.",
    )
    master_port: Any = Field(default="29500", description="torchrun rendezvous port")
    model_rev: str = Field(default="", description="Pinned Hugging Face snapshot when model is a repo id")


class PytorchXditUnifiedConfigFile(BaseModel):
    """
    Schema for unified PyTorch xDiT inference configuration files.

    Thresholds are supplied in a sibling ``threshold_json`` file referenced at the top level.
    Packaged files use the SGLang-style ``server_params`` + flat ``benchmark_params`` layout.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    comment: Optional[str] = Field(
        default=None,
        alias="_comment",
        description="Documentation only: human-readable config summary",
    )
    schema_version: int = Field(default=1, ge=1, description="Unified config schema version")
    framework: str = Field(default="xdit", description="Inference framework identifier")
    gpu_name: Optional[str] = Field(default=None, description="Target GPU name, e.g. '<changeme> mi325'")
    gpu_arch: str = Field(default="mi3xx", description="Target GPU architecture family")
    topology: str = Field(default="single", description="Execution topology: single or distributed")
    enforce_thresholds: bool = Field(
        default=True,
        description="When true, benchmark results must satisfy the selected GPU thresholds",
    )
    threshold_json: str = Field(description="Sibling threshold JSON filename")
    paths: PytorchXditUnifiedPaths = Field(description="Host path block")
    model: Optional[PytorchXditUnifiedModel] = Field(default=None, description="Legacy model identifier block")
    container: PytorchXditUnifiedContainer = Field(description="Container definition")
    params: Optional[PytorchXditUnifiedParams] = Field(
        default=None,
        description="Legacy nested benchmark parameters without embedded thresholds",
    )
    server_params: Optional[PytorchXditServerParams] = Field(
        default=None,
        description="SGLang-style model, topology, and execution-host fields",
    )
    benchmark_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Flat xDiT workload parameters (FLUX or WAN)",
    )
    inference: Optional[PytorchXditUnifiedInference] = Field(
        default=None,
        description="Optional runtime fields such as model_rev",
    )
    benchmark_serv_node: Optional[str] = Field(
        default=None,
        description="Single execution node selected from cluster node_dict",
    )
    nnodes: Optional[int] = Field(default=None, ge=1, description="Distributed node count")
    server_node_list: Optional[List[str]] = Field(
        default=None,
        description="Ordered server nodes for distributed jobs",
    )
    master_addr: str = Field(
        default="",
        description="torchrun rendezvous address. Empty probes the first address on the rank-0 node.",
    )
    master_port: int = Field(default=29500, ge=1, le=65535, description="torchrun rendezvous port")
    nccl_ib_hca: str = Field(default="", description="NCCL_IB_HCA for multi-node jobs")
    nccl_socket_ifname: str = Field(default="", description="NCCL_SOCKET_IFNAME for multi-node jobs")
    gloo_socket_ifname: str = Field(default="", description="GLOO_SOCKET_IFNAME for multi-node jobs")
    nccl_ib_gid_index: int = Field(default=3, ge=0, description="NCCL_IB_GID_INDEX for IB/RoCE")
    nccl_debug: str = Field(default="INFO", description="NCCL_DEBUG level")
    example_nccl_ib_hca: Optional[str] = Field(
        default=None,
        alias="_example_nccl_ib_hca",
        description="Documentation only: example NCCL_IB_HCA value",
    )
    example_nccl_socket_ifname: Optional[str] = Field(
        default=None,
        alias="_example_nccl_socket_ifname",
        description="Documentation only: example nccl_socket_ifname value",
    )
    example_gloo_socket_ifname: Optional[str] = Field(
        default=None,
        alias="_example_gloo_socket_ifname",
        description="Documentation only: example gloo_socket_ifname value",
    )

    @model_validator(mode="after")
    def validate_benchmark_present(self):
        backend = self.framework
        if self.server_params is not None and self.server_params.backend:
            backend = self.server_params.backend
        if str(backend).lower() not in ("xdit", "pytorch_xdit"):
            raise ValueError("framework/backend must be 'xdit' or 'pytorch_xdit'")
        if self.topology not in ("single", "distributed"):
            raise ValueError("topology must be 'single' or 'distributed'")
        nnodes = self.nnodes
        if nnodes is None and self.server_params is not None and self.server_params.nnodes not in (None, ""):
            nnodes = int(self.server_params.nnodes)
        elif nnodes is not None:
            nnodes = int(nnodes)
        else:
            nnodes = 1
        nested = 0
        if self.params is not None:
            nested = sum(
                workload is not None
                for workload in (
                    self.params.wan22_i2v_a14b,
                    self.params.flux1_dev_t2i,
                )
            )
        flat = self.benchmark_params if isinstance(self.benchmark_params, dict) else {}
        has_flat = bool(flat) and not any(key in flat for key in ("flux1_dev_t2i", "wan22_i2v_a14b"))
        has_nested_bp = any(isinstance(flat.get(key), dict) for key in ("flux1_dev_t2i", "wan22_i2v_a14b"))
        if nested != 1 and not has_flat and not has_nested_bp:
            raise ValueError(
                "config must include params.flux1_dev_t2i, params.wan22_i2v_a14b, or flat benchmark_params"
            )
        if self.server_params is None and self.model is None:
            raise ValueError("config must include server_params.model or model.id")
        return self

    @model_validator(mode="after")
    def validate_distributed_topology(self):
        nnodes = self.nnodes
        if nnodes is None and self.server_params is not None and self.server_params.nnodes not in (None, ""):
            nnodes = int(self.server_params.nnodes)
        elif nnodes is not None:
            nnodes = int(nnodes)
        else:
            nnodes = 1
        if (self.topology == "distributed" or nnodes > 1) and nnodes < 2:
            raise ValueError("topology='distributed' requires nnodes >= 2")
        return self


class PytorchXditThresholdFile(BaseModel):
    """Schema for sibling xDiT threshold JSON files."""

    model_config = ConfigDict(extra="forbid")

    thresholds: Dict[str, PytorchXditExpectedResults] = Field(
        default_factory=dict,
        description="GPU-keyed latency thresholds",
    )

    @model_validator(mode="before")
    @classmethod
    def collect_gpu_thresholds(cls, data):
        if not isinstance(data, dict):
            return data
        thresholds = {}
        for key, value in data.items():
            if isinstance(key, str) and key.startswith("_"):
                continue
            thresholds[key] = value
        return {"thresholds": thresholds}

    @model_validator(mode="after")
    def validate_has_auto_or_specific(self):
        keys = self.thresholds
        if not keys:
            raise ValueError("threshold file must contain at least one GPU type threshold")
        if "auto" not in keys and not any(k in keys for k in ["mi300x", "mi325", "mi350", "mi355"]):
            raise ValueError("threshold file must contain either 'auto' or a specific GPU type (mi300x, mi325, etc.)")
        return self


def is_pytorch_xdit_unified_config(raw_config):
    """Return True when a loaded dict uses the unified xDiT layout."""
    if not isinstance(raw_config, dict):
        return False
    if not isinstance(raw_config.get("paths"), dict) or not isinstance(raw_config.get("container"), dict):
        return False
    framework = str(raw_config.get("framework") or "").lower()
    if framework in ("xdit", "pytorch_xdit"):
        return True
    backend = str((raw_config.get("server_params") or {}).get("backend") or "").lower()
    if backend in ("xdit", "pytorch_xdit"):
        return True
    threshold = str(raw_config.get("threshold_json") or "").lower()
    return "pytorch_xdit" in threshold


# =============================================================================
# Shared Config Blocks
# =============================================================================
#
# Blocks every suite's config is built from. Keys that start with ``_`` are
# comments: each block drops them at its own level, so a ``_`` key inside a
# free-form map such as ``container.env`` reaches the suite unchanged.


def _drop_comment_keys(value):
    if isinstance(value, dict):
        return {key: item for key, item in value.items() if not (isinstance(key, str) and key.startswith("_"))}
    return value


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _drop_comments(cls, data):
        return _drop_comment_keys(data)


class _Allow(_Forbid):
    model_config = ConfigDict(extra="allow")


class _DropUnset(_Forbid):
    @model_serializer(mode="wrap")
    def _drop_unset(self, handler):
        return {key: value for key, value in handler(self).items() if value is not None}


Paths = create_model(
    "Paths",
    __base__=_Forbid,
    shared_fs=(str, ...),
    models_dir=(str, ...),
    log_dir=(str, ...),
    hf_token_file=(str, ...),
    # Host-user-namespaced scratch for the jaxmaxtext launchers, which set it to
    # /tmp/{user-id}/jaxmaxtext so container-root /tmp/root is never used.
    temp_dir=(str, ""),
)

ModelSpec = create_model(
    "ModelSpec",
    __base__=_Forbid,
    id=(str, ...),
    remote=(Literal[0, 1], ...),
    precision=(str, ""),
)

# One part of a Hugging Face repo ID, per huggingface_hub's validate_repo_id:
# word characters, "-" and ".", at most 96, starting and ending on a word character.
_HF_ID_PART = r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?"
_HF_ID_RE = re.compile(rf"{_HF_ID_PART}/{_HF_ID_PART}")


def _check_hf_id(value):
    if not _HF_ID_RE.fullmatch(value) or "--" in value or ".." in value or value.endswith(".git"):
        raise ValueError("must be a Hugging Face repo ID of the form org/name, not a path")
    return value


# The Hugging Face repo ID of the model. Set it whenever the config names a model,
# and never derive it from model.id or server_params.model: those may be local
# weight paths.
HfId = Annotated[str, AfterValidator(_check_hf_id)]

# The base the shared inference variant configs build on.
_ForbidWithHfId = create_model(
    "_ForbidWithHfId",
    __base__=_Forbid,
    hf_id=(Optional[HfId], None),
)

RuntimeSpec = create_model(
    "RuntimeSpec",
    __base__=_Allow,
    name=(str, ...),
    args=(Dict[str, Any], Field(default_factory=dict)),
)

# The container orchestrator reads ``env`` as ``docker run -e`` arguments, so
# ``container.model_dump()`` forwards it to the runtime as written.
ContainerSpec = create_model(
    "ContainerSpec",
    __base__=_Forbid,
    lifetime=(Literal["no_launch", "per_run", "persistent"], "per_run"),
    name=(str, ...),
    image=(str, ...),
    runtime=(RuntimeSpec, ...),
    env=(Dict[str, str], Field(default_factory=dict)),
)

# The ``docker run`` options the container runtime reads. An optional key left
# unset is dropped from the dump, so the runtime keeps its own default for it.
RuntimeArgs = create_model(
    "RuntimeArgs",
    __base__=_DropUnset,
    network=(str, "host"),
    ipc=(str, "host"),
    privileged=(bool, True),
    volumes=(List[str], Field(default_factory=list)),
    devices=(List[str], Field(default_factory=list)),
    cap_add=(Optional[List[str]], None),
    security_opt=(Optional[List[str]], None),
    group_add=(Optional[List[Union[str, int]]], None),
    ulimit=(Optional[List[str]], None),
    user=(Optional[Union[str, int]], None),
    shm_size=(Optional[Union[str, int]], None),
    registry=(Optional[Dict[str, str]], None),
)


# =============================================================================
# Inference Config Blocks
# =============================================================================
#
# The blocks every inference engine's config shares. An engine's model is
# ``create_model(__base__=InferenceVariantConfig, <engine block>)`` in its own
# loader module, with one after-validator for the checks only it needs.

_HF_TOKEN_ENV = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})
_CELL_KEY_RE = re.compile(r"^ISL=([1-9]\d*),OSL=([1-9]\d*),TP=([1-9]\d*),PP=([1-9]\d*),CONC=([1-9]\d*)$")
_CELL_KEY_AXES = ("isl", "osl", "tp", "pp", "concurrency")
_FLAG_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
# Field names are lowercase and env names uppercase; a mixed-case key can be a token.
_PLAIN_KEY_RE = re.compile(r"^(?:[a-z_][a-z0-9_]*|[A-Z_][A-Z0-9_]*)$")
# Client flags the harness sets for every cell.
HARNESS_CLIENT_FLAGS = frozenset(
    {
        "model",
        "backend",
        "base_url",
        "max_concurrency",
        "random_input_len",
        "random_output_len",
        "result_dir",
        "result_filename",
        "percentile_metrics",
        "metric_percentiles",
    }
)
# Server flags the harness sets on a multinode launch.
HARNESS_SERVER_FLAGS = frozenset({"master_addr", "node_rank"})


def parse_cell_key(key):
    """Return a cell key's axes as ints; the key reads ``ISL=<n>,OSL=<n>,TP=<n>,PP=<n>,CONC=<n>``."""
    match = _CELL_KEY_RE.fullmatch(key) if isinstance(key, str) else None
    if not match:
        raise ValueError("not a cell key of the form ISL=<n>,OSL=<n>,TP=<n>,PP=<n>,CONC=<n>")
    return dict(zip(_CELL_KEY_AXES, (int(number) for number in match.groups())))


def _check_cell_key(key):
    parse_cell_key(key)
    return key


CellKey = Annotated[str, AfterValidator(_check_cell_key)]


def check_flags(flags, section, reserved):
    """Check a snake_case flag map: names, value shapes, and no flag the harness sets itself."""
    for name, value in flags.items():
        if not _FLAG_NAME_RE.fullmatch(name):
            raise ValueError(f"{section}: flag names must be snake_case")
        if isinstance(value, list) and any(isinstance(item, (list, dict)) for item in value):
            raise ValueError(f"{section}.{name}: lists may hold scalar values only")
        if isinstance(value, dict):
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                raise ValueError(f"{section}.{name} must be JSON serializable") from None
    harness = sorted(set(flags) & set(reserved))
    if harness:
        raise ValueError(f"{section} cannot set harness fields: {harness}")


FlagMap = Annotated[Dict[str, Any], BeforeValidator(_drop_comment_keys)]

# A threshold value as written: a number, never quoted.
FiniteNumber = Union[StrictInt, Annotated[float, Field(strict=True, allow_inf_nan=False)]]

ThresholdSpec = create_model(
    "ThresholdSpec",
    __base__=_Forbid,
    kind=(Literal["min", "max", "info"], ...),
    value=(FiniteNumber, ...),
    optional=(bool, False),
)

ThresholdCell = Annotated[Dict[str, ThresholdSpec], BeforeValidator(_drop_comment_keys)]

ThresholdAccuracy = create_model(
    "ThresholdAccuracy",
    __base__=_Forbid,
    lm_eval=(Dict[str, ThresholdCell], Field(default_factory=dict)),
    custom_eval=(Dict[str, ThresholdCell], Field(default_factory=dict)),
    quant_parity=(ThresholdCell, Field(default_factory=dict)),
    mtp_quality=(ThresholdCell, Field(default_factory=dict)),
)


class _ThresholdFileBase(_Forbid):
    @model_validator(mode="before")
    @classmethod
    def _drop_comments(cls, data):
        data = _drop_comment_keys(data)
        if not isinstance(data, dict) or (isinstance(data.get("cells"), dict) and set(data) <= {"cells", "accuracy"}):
            return data
        cells = {key: value for key, value in data.items() if key != "accuracy"}
        grouped = {"cells": cells}
        if "accuracy" in data:
            grouped["accuracy"] = data["accuracy"]
        return grouped

    @model_serializer(mode="wrap")
    def _flatten_cells(self, handler):
        data = handler(self)
        return {**data.pop("cells", {}), **data}

    def get(self, cell_key, default=None):
        """A cell's specs as written, as plain dicts, for the code that reads threshold dicts."""
        cell = self.cells.get(cell_key)
        if cell is None:
            return default
        return {metric: spec.model_dump(exclude_unset=True) for metric, spec in cell.items()}


# A threshold file: one section of metric specs per cell key, plus ``accuracy``,
# which mirrors the config's accuracy block. Each engine checks metric names.
ThresholdFile = create_model(
    "ThresholdFile",
    __base__=_ThresholdFileBase,
    cells=(Dict[CellKey, ThresholdCell], Field(default_factory=dict)),
    accuracy=(ThresholdAccuracy, Field(default_factory=ThresholdAccuracy)),
)

ServingRuntimeSpec = create_model(
    "ServingRuntimeSpec",
    __base__=_Forbid,
    name=(Literal["docker"], "docker"),
    args=(RuntimeArgs, Field(default_factory=RuntimeArgs)),
)

ServingContainerSpec = create_model(
    "ServingContainerSpec",
    __base__=ContainerSpec,
    runtime=(ServingRuntimeSpec, Field(default_factory=ServingRuntimeSpec)),
)

# Libraries that move the KV cache between prefill and decode, in SGLang's names.
KV_TRANSFER_BACKENDS = ("mooncake", "mori", "nixl")
_ROLE_ENGINE_ARGS = ("prefill_engine_args", "decode_engine_args")


def _check_engine_args(self):
    reserved = set(type(self).model_fields) | HARNESS_SERVER_FLAGS
    check_flags(self.engine_args, "engine_args", reserved)
    for name in _ROLE_ENGINE_ARGS:
        check_flags(getattr(self, name), name, reserved)
    return self


def check_kv_transfer_backend(server):
    """Fail a disaggregated run's ``server_params`` that names no KV-transfer backend."""
    if server.kv_transfer_backend is None:
        raise ValueError(
            "disaggregated runs need server_params.kv_transfer_backend: one of " + ", ".join(KV_TRANSFER_BACKENDS)
        )


def _check_dp_divides_tp(self):
    if self.tp % self.dp:
        raise ValueError(f"tp must be a multiple of dp, got tp={self.tp} dp={self.dp}")
    return self


# One class for every engine; any other server flag goes in ``engine_args``.
ServingServerParams = create_model(
    "ServingServerParams",
    __base__=_Forbid,
    __validators__={
        "_check_engine_args": model_validator(mode="after")(_check_engine_args),
        "_check_dp_divides_tp": model_validator(mode="after")(_check_dp_divides_tp),
    },
    model=(str, ...),
    tp=(PositiveInt, ...),
    pp=(PositiveInt, 1),
    dp=(PositiveInt, 1),
    # Expert parallel across all tp GPUs; dp > 1 splits them into dp attention ranks.
    ep=(StrictBool, False),
    port=(int, 8888),
    master_port=(int, 29501),
    # null means 1. Nothing checks a floor for distributed runs yet: the suite, not
    # the config, picks the mode, so that check belongs where hosts are picked.
    nnodes=(Optional[PositiveInt], None),
    # Disaggregated only; null splits nnodes in half.
    prefill_nnodes=(Optional[PositiveInt], None),
    max_model_length=(Optional[PositiveInt], None),
    # Native server flags in snake_case; true writes a bare flag.
    engine_args=(FlagMap, Field(default_factory=dict)),
    # Disaggregated only: native flags for one role.
    prefill_engine_args=(FlagMap, Field(default_factory=dict)),
    decode_engine_args=(FlagMap, Field(default_factory=dict)),
    # Disaggregated only, and required there.
    kv_transfer_backend=(Optional[Literal[KV_TRANSFER_BACKENDS]], None),
)


def _check_client_args(self):
    check_flags(self.client_args, "client_args", set(type(self).model_fields) | HARNESS_CLIENT_FLAGS)
    return self


# One class for every engine; any other client flag goes in ``client_args``.
ServingBenchmarkParams = create_model(
    "ServingBenchmarkParams",
    __base__=_Forbid,
    __validators__={"_check_client_args": model_validator(mode="after")(_check_client_args)},
    num_prompts=(PositiveInt, ...),
    random_range_ratio=(float, 0.0),
    seed=(int, 0),
    request_rate=(Union[str, float], "inf"),
    burstiness=(float, 1.0),
    random_prefix_len=(int, 0),
    tokenizer_mode=(str, "auto"),
    # Single-node output throughput; multinode cells report scaling against it.
    scaling_baseline_output_throughput=(Optional[float], None),
    # Native client flags in snake_case.
    client_args=(FlagMap, Field(default_factory=dict)),
)

# Seconds to wait; null keeps the engine's default.
Timeouts = create_model(
    "Timeouts",
    __base__=_Forbid,
    server_ready_s=(Optional[PositiveInt], None),
    client_s=(Optional[PositiveInt], None),
)


class AccuracyTask(_Forbid):
    """One lm-evaluation-harness 0.4.12 run against the live OpenAI-compatible server.

    CVS owns the endpoint, model path, output path and sample logging. Every
    other supported ``lm_eval run`` setting has a field at its 0.4.12 default.
    """

    id: str
    # ``task`` remains accepted so existing Atom and vLLM configs need no
    # migration. ``tasks`` is the lm-eval 0.4.12 spelling and supports a
    # comma-separated string or a list of task names.
    tasks: Optional[Union[str, List[str]]] = None
    task: Optional[str] = None

    # CVS/OpenAI adapter selection. These are deliberately narrower than
    # lm-eval's generic --model field because CVS always targets a live local
    # OpenAI-compatible server.
    backend: str = ""
    lm_eval_model: Optional[Literal["local-completions", "local-chat-completions"]] = None
    extra_model_args: str = ""
    num_concurrent: int = 8

    # lm-eval 0.4.12 evaluation settings.
    num_fewshot: Optional[int] = None
    batch_size: str = "1"
    max_batch_size: Optional[int] = None
    device: Optional[str] = None
    gen_kwargs: Dict[str, Any] = Field(default_factory=dict)
    limit: Optional[float] = None
    samples: Optional[Union[str, Dict[str, Any]]] = None
    use_cache: Optional[str] = None
    cache_requests: Optional[Literal["true", "refresh", "delete"]] = None
    check_integrity: bool = False
    system_instruction: Optional[str] = None
    apply_chat_template: Union[bool, str] = False
    fewshot_as_multiturn: Optional[bool] = None
    include_path: Optional[str] = None
    predict_only: bool = False
    seed: List[Optional[int]] = Field(default_factory=lambda: [0, 1234, 1234, 1234])
    trust_remote_code: bool = False
    confirm_run_unsafe_code: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # CVS controls execution duration, not lm-eval.
    exec_timeout_sec: int = 4 * 60 * 60

    @field_validator("apply_chat_template", mode="before")
    @classmethod
    def _coerce_boolean_template_values(cls, value):
        if isinstance(value, str) and value.lower() in {"true", "false", "0", "1"}:
            return value.lower() in {"true", "1"}
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def _normalize_seed(cls, value):
        defaults = [0, 1234, 1234, 1234]
        if isinstance(value, int):
            return [value] * 4
        if isinstance(value, str):
            value = value.split(",")
        if isinstance(value, list):
            normalized = [None if item is None or item == "None" else int(item) for item in value]
            if len(normalized) == 1:
                return normalized * 4
            if len(normalized) == 3:
                return [*normalized, defaults[3]]
            return normalized
        return value

    @field_validator("tasks", mode="before")
    @classmethod
    def _reject_empty_task_lists(cls, value):
        if value == []:
            raise ValueError("tasks must not be empty")
        return value

    @field_validator("seed")
    @classmethod
    def _validate_seed_count(cls, value):
        if len(value) != 4:
            raise ValueError("seed must contain exactly four values: python,numpy,torch,fewshot")
        return value

    @model_validator(mode="after")
    def _resolve_legacy_task_alias(self):
        if self.tasks is None and self.task is None:
            raise ValueError("one of tasks or task is required")
        if self.tasks is None:
            self.tasks = self.task
        elif self.task is not None and self.task_names() != self._split_task_string(self.task):
            raise ValueError("task and tasks disagree")
        # Preserve the historical public attribute for Atom and callers that
        # consume a single comma-separated task selector.
        task_names = self.task_names()
        if not task_names:
            raise ValueError("tasks must contain at least one task name")
        self.task = ",".join(task_names)
        return self

    @staticmethod
    def _split_task_string(value):
        return [item.strip() for item in value.split(",") if item.strip()]

    def task_names(self):
        if isinstance(self.tasks, list):
            return self.tasks
        return self._split_task_string(self.tasks or "")

    @property
    def resolved_lm_eval_model(self):
        if self.lm_eval_model:
            return self.lm_eval_model
        return "local-chat-completions" if self.apply_chat_template else "local-completions"


def _duplicate_ids(items):
    return sorted(item_id for item_id, count in Counter(item.id for item in items).items() if count > 1)


def _check_unique_task_ids(self):
    dupes = _duplicate_ids(self.tasks)
    if dupes:
        raise ValueError(f"duplicate task id(s): {', '.join(repr(d) for d in dupes)}")
    return self


# The lm-eval tasks a config runs; an empty list runs none.
LmEval = create_model(
    "LmEval",
    __base__=_Forbid,
    __validators__={"_check_unique_task_ids": model_validator(mode="after")(_check_unique_task_ids)},
    tasks=(List[AccuracyTask], Field(default_factory=list)),
)

NiahEval = create_model(
    "NiahEval",
    __base__=_Forbid,
    type=(Literal["niah"], ...),
    id=(str, ...),
    isl=(PositiveInt, ...),
    osl=(PositiveInt, 32),
    num_prompts=(PositiveInt, 8),
    seed=(int, 42),
    enable_thinking=(Optional[StrictBool], None),
)

QuantParityConfig = create_model(
    "QuantParityConfig",
    __base__=_Forbid,
    enabled=(bool, False),
    probe_prompt=(str, "The capital of France is"),
)

MtpQualityConfig = create_model(
    "MtpQualityConfig",
    __base__=_Forbid,
    enabled=(bool, False),
    chat_template_prompt=(str, "Say hello in one short sentence."),
    chat_template_expected_sha256=(str, ""),
)


def _check_unique_custom_eval_ids(self):
    dupes = _duplicate_ids(self.custom_eval)
    if dupes:
        raise ValueError(f"duplicate custom_eval id(s): {dupes}")
    return self


AccuracyConfig = create_model(
    "AccuracyConfig",
    __base__=_Forbid,
    __validators__={"_check_unique_custom_eval_ids": model_validator(mode="after")(_check_unique_custom_eval_ids)},
    lm_eval=(LmEval, Field(default_factory=LmEval)),
    # niah is the only custom eval type; a new type joins NiahEval in a union on ``type``.
    custom_eval=(List[NiahEval], Field(default_factory=list)),
    quant_parity=(QuantParityConfig, Field(default_factory=QuantParityConfig)),
    mtp_quality=(MtpQualityConfig, Field(default_factory=MtpQualityConfig)),
)


def _printable_key(key):
    """The key itself when it is a plain name or a cell key, else ``<key>``."""
    if isinstance(key, str) and (_PLAIN_KEY_RE.fullmatch(key) or _CELL_KEY_RE.fullmatch(key)):
        return key
    return "<key>"


def _reject_changeme(cls, value, info):
    found = find_placeholders(value, format_key=_printable_key)
    if found == [""]:
        raise ValueError("replace <changeme> with the value for your setup")
    if found:
        raise ValueError(f"replace <changeme> with the value for your setup in {', '.join(found)}")
    return value


def _check_container_env(cls, value):
    if not isinstance(value, dict):
        return value
    runtime = value.get("runtime")
    args = runtime.get("args") if isinstance(runtime, dict) else None
    if isinstance(args, dict) and "env" in args:
        raise ValueError("runtime.args.env is not read; set these variables in container.env")
    env = value.get("env")
    tokens = sorted(str(name) for name in (env if isinstance(env, dict) else {}) if str(name).upper() in _HF_TOKEN_ENV)
    if tokens:
        raise ValueError(
            f"env must not set {tokens}; put the Hugging Face token in the file named by paths.hf_token_file"
        )
    return value


def _drop_sweep_comments(cls, value):
    if not isinstance(value, dict):
        return value
    return {key: _drop_comment_keys(entry) for key, entry in _drop_comment_keys(value).items()}


# One server serves every cell, so a cell can override only client flags.
_CELL_RESERVED = HARNESS_CLIENT_FLAGS | set(ServingServerParams.model_fields) | {"client_args"}


def _check_sweeps_and_runs(self):
    parallel = (self.server_params.tp, self.server_params.pp)
    for key, overrides in self.sweeps.items():
        axes = parse_cell_key(key)
        if (axes["tp"], axes["pp"]) != parallel:
            raise ValueError(f"sweeps.{key}: TP and PP must equal server_params.tp and server_params.pp")
        check_flags(overrides, f"sweeps.{key}", _CELL_RESERVED)
    if not self.runs:
        raise ValueError("runs must list at least one sweeps key")
    repeated = [index for index, key in enumerate(self.runs) if key in self.runs[:index]]
    if repeated:
        raise ValueError(f"runs repeats an earlier entry at {', '.join(f'runs.{index}' for index in repeated)}")
    unknown = [index for index, key in enumerate(self.runs) if key not in self.sweeps]
    if unknown:
        raise ValueError(f"runs names keys missing from sweeps at {', '.join(f'runs.{index}' for index in unknown)}")
    return self


def _check_threshold_coverage(self):
    if self.enforce_thresholds:
        missing = [key for key in self.runs if key not in self.thresholds.cells]
        if missing:
            raise ValueError(f"runs missing from the threshold file: {missing}")
    return self


class _InferenceVariantBase(_ForbidWithHfId):
    def lm_eval_tasks(self):
        """A new list of the lm-eval tasks to run, in config order."""
        return list(self.accuracy.lm_eval.tasks)

    def lm_eval_thresholds(self, task_id):
        """A new dict of one lm-eval task's threshold specs as written, as plain dicts; ``{}`` when it has none."""
        cell = self.thresholds.accuracy.lm_eval.get(task_id, {})
        return {metric: spec.model_dump(exclude_unset=True) for metric, spec in cell.items()}


# The config every inference engine shares. ``thresholds`` holds the threshold
# file the loader attached; with ``enforce_thresholds`` true, every run needs a
# threshold cell, and a threshold cell need not be run.
InferenceVariantConfig = create_model(
    "InferenceVariantConfig",
    __base__=_InferenceVariantBase,
    __validators__={
        "_reject_changeme": field_validator("*", mode="before")(_reject_changeme),
        "_check_container_env": field_validator("container", mode="before")(_check_container_env),
        "_drop_sweep_comments": field_validator("sweeps", mode="before")(_drop_sweep_comments),
        "_check_sweeps_and_runs": model_validator(mode="after")(_check_sweeps_and_runs),
        "_check_threshold_coverage": model_validator(mode="after")(_check_threshold_coverage),
    },
    # false records every metric without failing.
    enforce_thresholds=(bool, True),
    # Threshold file next to the config or packaged. For "", attach_threshold_file
    # sets enforce_thresholds false, so metrics record without gating.
    threshold_json=(str, ""),
    paths=(Paths, ...),
    container=(ServingContainerSpec, ...),
    server_params=(ServingServerParams, ...),
    benchmark_params=(ServingBenchmarkParams, ...),
    timeouts=(Timeouts, Field(default_factory=Timeouts)),
    # Cell key -> client flags for that cell only.
    sweeps=(Dict[CellKey, Dict[str, Any]], ...),
    # The sweeps keys to run, in order.
    runs=(List[str], ...),
    accuracy=(AccuracyConfig, Field(default_factory=AccuracyConfig)),
    thresholds=(ThresholdFile, Field(default_factory=ThresholdFile)),
)

# The non-accuracy metrics a unified inference threshold file gates, statistic first.
# A suite adds each one a threshold cell lacks as ``info`` (``fill_info_specs``).
UNIFIED_GATED_METRICS = frozenset(
    {
        "output_throughput",
        "total_token_throughput",
        *(f"{stat}_{name}_ms" for name in ("ttft", "tpot", "e2el") for stat in ("mean", "median", "p90", "p95", "p99")),
        *(f"{stat}_itl_ms" for stat in ("mean", "median", "p95", "p99")),
        "success_rate",
        "failed",
        "peak_gpu_memory_mb",
        "model_load_memory_mb",
        "model_load_s",
        "gpu_bandwidth_util_pct",
        "gpu_compute_util_pct",
        "p50_queue_time_ms",
        "p95_queue_time_ms",
        "p50_prefill_time_ms",
        "p95_prefill_time_ms",
    }
)


def fill_info_specs(thresholds, gated, required=frozenset(), unreported=frozenset()):
    """Add an ``info`` spec for each ``gated`` metric a threshold cell lacks.

    ``thresholds`` is a raw threshold dict after old-key conversion. Metrics in
    ``required`` are left out so coverage still fails a file that lacks them,
    and so are the ``unreported`` ones the suite can't produce. Every spec the
    file sets is kept, no cell is added, and ``accuracy`` is untouched.
    Returns a new dict.
    """
    fill = sorted(set(gated) - set(required) - set(unreported))
    filled = {}
    for key, cell in thresholds.items():
        if key == "accuracy" or key.startswith("_") or not isinstance(cell, dict):
            filled[key] = cell
            continue
        filled[key] = {**cell, **{metric: {"kind": "info", "value": 0} for metric in fill if metric not in cell}}
    return filled


# Shared fields a suite may not run yet, each true when a config sets it off its default.
_NOT_IMPLEMENTED_FIELDS = {
    "server_params.dp": lambda config: config.server_params.dp != 1,
    "server_params.ep": lambda config: config.server_params.ep,
    "server_params.prefill_nnodes": lambda config: config.server_params.prefill_nnodes is not None,
    "server_params.prefill_engine_args": lambda config: bool(config.server_params.prefill_engine_args),
    "server_params.decode_engine_args": lambda config: bool(config.server_params.decode_engine_args),
    "server_params.kv_transfer_backend": lambda config: config.server_params.kv_transfer_backend is not None,
    "benchmark_params.scaling_baseline_output_throughput": lambda config: (
        config.benchmark_params.scaling_baseline_output_throughput is not None
    ),
    "benchmark_params.seed": lambda config: config.benchmark_params.seed != 0,
    "benchmark_params.request_rate": lambda config: str(config.benchmark_params.request_rate).lower() != "inf",
    "benchmark_params.burstiness": lambda config: config.benchmark_params.burstiness != 1.0,
    "benchmark_params.random_prefix_len": lambda config: config.benchmark_params.random_prefix_len != 0,
    "benchmark_params.tokenizer_mode": lambda config: config.benchmark_params.tokenizer_mode != "auto",
    "benchmark_params.client_args": lambda config: bool(config.benchmark_params.client_args),
    "accuracy.custom_eval": lambda config: bool(config.accuracy.custom_eval),
    "accuracy.quant_parity": lambda config: config.accuracy.quant_parity != QuantParityConfig(),
    "accuracy.mtp_quality": lambda config: config.accuracy.mtp_quality != MtpQualityConfig(),
}
_ENGINE_ARGS_FIELD = "server_params.engine_args."


def not_implemented_names(config, fields=(), metrics=frozenset(), threshold_sections=()):
    """What an inference config sets that its suite can't run yet, in a stable order.

    ``fields`` names shared fields, in the order to report them, or
    ``server_params.engine_args.<flag>`` for a native flag the suite can't
    honor; each counts when set off its default. ``metrics`` are names the suite
    can't report: any threshold spec on one counts, ``info`` included.
    ``threshold_sections`` are accuracy threshold sections, such as
    ``custom_eval``, that count when not empty. An unknown field or section name raises.
    """
    names = []
    for name in fields:
        if name.startswith(_ENGINE_ARGS_FIELD):
            if name[len(_ENGINE_ARGS_FIELD) :] in config.server_params.engine_args:
                names.append(name)
            continue
        if name not in _NOT_IMPLEMENTED_FIELDS:
            raise ValueError(f"no not-implemented check for {name}")
        if _NOT_IMPLEMENTED_FIELDS[name](config):
            names.append(name)
    names.extend(
        f"thresholds {cell_key}.{metric}"
        for cell_key, cell in config.thresholds.cells.items()
        for metric in cell
        if metric in metrics
    )
    for section in threshold_sections:
        if section not in ThresholdAccuracy.model_fields:
            raise ValueError(f"no accuracy threshold section {section}")
        if getattr(config.thresholds.accuracy, section):
            names.append(f"thresholds accuracy.{section}")
    return names


def check_not_implemented(suite, names):
    """Raise one error naming every ``not_implemented_names`` entry, or nothing when there are none."""
    if names:
        raise ValueError(f"not implemented for {suite}: {', '.join(names)}; leave them at their defaults")


_SOCKET_ENV = frozenset({"NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"})


def container_ib_hcas(container):
    """The devices ``container.env.NCCL_IB_HCA`` names, or None when it is not set."""
    value = container.env.get("NCCL_IB_HCA")
    if value is None:
        return None
    return [device.strip() for device in value.split(",") if device.strip()]


def container_sets_sockets(container):
    return bool(_SOCKET_ENV & set(container.env))


def check_container_network_env(container):
    """Fail socket interface variables set only in part or left empty, and an NCCL_IB_HCA naming no device."""
    env = container.env
    sockets = _SOCKET_ENV & set(env)
    if sockets and sockets != _SOCKET_ENV:
        raise ValueError(
            f"container.env must set all socket interface variables together; missing: {sorted(_SOCKET_ENV - sockets)}"
        )
    empty = sorted(name for name in sockets if not env[name].strip())
    if empty:
        raise ValueError(f"container.env socket interface variables cannot be empty: {empty}")
    if "NCCL_IB_HCA" in env and not container_ib_hcas(container):
        raise ValueError("container.env.NCCL_IB_HCA must name at least one device")


def poll_schedule(total_s, first_wait_s, interval_s):
    """The first wait and poll count that spend a ``timeouts`` total.

    The first wait is capped at the total, and there is always at least one poll.
    """
    if interval_s <= 0:
        raise ValueError(f"poll interval must be positive, got {interval_s}")
    for name, value in (("total", total_s), ("first wait", first_wait_s)):
        if value < 0:
            raise ValueError(f"poll {name} must not be negative, got {value}")
    first = min(first_wait_s, total_s)
    return first, max(1, math.ceil((total_s - first) / interval_s))


def validation_problem_lines(exc):
    """One ``field.path: message`` line per error in a pydantic ``ValidationError``, never an input value.

    A key that fails its own check prints as ``<key>`` in every line under it, and
    so does an unknown key that isn't a plain name: a misplaced value can land there.
    """
    errors = exc.errors(include_input=False, include_url=False)
    # A threshold file's cells are grouped under ``cells`` only inside the model.
    locs = [
        tuple(
            part
            for index, part in enumerate(error["loc"])
            if not (part == "cells" and error["loc"][index - 1 : index] == ("thresholds",))
        )
        for error in errors
    ]
    rejected = {loc[:index] for loc in locs for index, part in enumerate(loc) if part == "[key]"}
    lines = []
    for error, loc in zip(errors, locs):
        parts = []
        for index, part in enumerate(loc):
            if part == "[key]":
                continue
            unknown = error["type"] == "extra_forbidden" and index == len(loc) - 1
            if loc[: index + 1] in rejected or (unknown and _printable_key(part) != part):
                part = "<key>"
            parts.append(part)
        location = ".".join(str(part) for part in parts) or "(config)"
        lines.append(f"{location}: {error['msg'].removeprefix('Value error, ')}")
    return lines


# =============================================================================
# Old Config Keys
# =============================================================================

logger = logging.getLogger(__name__)

OLD_KEY_DROPPED = object()
OLD_KEY_UNMAPPED = object()
_OLD_VALUE = object()
_MISSING = object()


def _config_path_parts(path):
    return tuple(path) if isinstance(path, tuple) else tuple(path.split("."))


class OldKey:
    """Row of an old-keys table that moves an old key to ``new_path``.

    ``value`` replaces the old value, for a rule that computes the new value
    from several old keys; such a row is written even when its own old path is
    absent, provided the input holds some old key. ``keep_old`` copies the value and leaves the old key in place.
    ``conflict`` decides what happens when ``new_path`` already holds a
    different value: ``"fail"`` raises, ``"replace"`` overwrites it.
    """

    def __init__(self, new_path, value=_OLD_VALUE, keep_old=False, conflict="fail"):
        if conflict not in ("fail", "replace"):
            raise ValueError(f"Unknown old-key conflict rule: {conflict}")
        self.new_path = _config_path_parts(new_path)
        self.value = value
        self.keep_old = keep_old
        self.conflict = conflict


def _get_config_path(config, parts):
    node = config
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _same_old_key_row(first, second):
    if isinstance(first, OldKey) and isinstance(second, OldKey):
        return (first.new_path, first.value, first.keep_old, first.conflict) == (
            second.new_path,
            second.value,
            second.keep_old,
            second.conflict,
        )
    return first is second


def _check_dotted_path(config, path):
    """Fail a dotted string path that misses because a key on its way holds a dot itself."""
    parts = path.split(".")
    if _get_config_path(config, parts) is not _MISSING:
        return
    node = config
    for index, part in enumerate(parts):
        if not isinstance(node, dict):
            return
        if any(".".join(parts[index:end]) in node for end in range(index + 2, len(parts) + 1)):
            raise ValueError(f"Old-key path {path} matches nothing; write it as a tuple of keys")
        if part not in node:
            return
        node = node[part]


def _expand_old_key_rows(config, table, rules, check_dotted):
    rows = {}
    entries = list(table.items())
    for rule in rules:
        entries.extend(rule(config).items())
    for path, row in entries:
        if check_dotted and isinstance(path, str):
            _check_dotted_path(config, path)
        parts = _config_path_parts(path)
        if isinstance(row, (str, tuple)):
            row = OldKey(row)
        if not isinstance(row, OldKey) and row is not OLD_KEY_DROPPED and row is not OLD_KEY_UNMAPPED:
            raise ValueError(f"Old-key row for {'.'.join(parts)} is not a path, OldKey or OLD_KEY_* marker")
        if parts in rows and not _same_old_key_row(rows[parts], row):
            raise ValueError(f"Old-key rows disagree for {'.'.join(parts)}")
        rows[parts] = row
    return {
        parts: row
        for parts, row in rows.items()
        if _get_config_path(config, parts) is not _MISSING or (isinstance(row, OldKey) and row.value is not _OLD_VALUE)
    }


def _write_old_key_value(converted, old_name, row, value, label, prefix, written):
    new_name = prefix + ".".join(row.new_path)
    node = converted
    for depth, part in enumerate(row.new_path[:-1], start=1):
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"{prefix}{'.'.join(row.new_path[:depth])} must be an object to hold {new_name}")
    key = row.new_path[-1]
    if key in node and row.conflict == "fail":
        if node[key] != value:
            other = written.get(row.new_path, new_name)
            raise ValueError(
                f"Conflicting {label} options: {old_name} and {other} must have the same value when both are provided"
            )
        return
    node[key] = value
    written[row.new_path] = old_name


def _drop_emptied_parents(config, parts):
    while parts and _get_config_path(config, parts) == {}:
        _get_config_path(config, parts[:-1]).pop(parts[-1])
        parts = parts[:-1]


def resolve_old_keys(
    config,
    table,
    rules=(),
    message="Deprecated config keys: {keys}. Use the new names; old keys will be removed in a future release.",
    label="config",
    prefix="",
    drop_emptied=True,
    check_dotted=True,
):
    """Map old config keys to their new paths, or drop them.

    ``table`` maps an old path to a row: a new path, an ``OldKey``,
    ``OLD_KEY_DROPPED``, or ``OLD_KEY_UNMAPPED`` for a key that has no place
    in the new format. A path is a dotted string, or a tuple of keys for a key
    that holds a dot. Each of ``rules`` is a function that reads the input
    config and returns more rows, so it can decide from a value or compute one
    value from several keys. Rows for paths the input does not hold are
    ignored, and two different rows for one path fail.

    Every old value is read from the input before any key is moved, so rows
    may overlap or chain. Returns a converted deep copy and one warning message
    naming each old key, built from ``message`` by replacing ``{keys}``, or the
    input and ``None`` when no old key is present. An unmapped key raises
    ``ValueError`` naming its path, never its value. ``prefix`` is prepended to
    every path in messages. A parent that moving or dropping its keys left
    empty is dropped too, unless ``drop_emptied`` is false. A dotted string
    path that misses because a key on its way holds a dot fails, unless
    ``check_dotted`` is false. Callers that load a config pass the combined message of all their calls to
    ``warn_old_keys`` once.
    """
    if not isinstance(config, dict):
        return config, None
    rows = _expand_old_key_rows(config, table, rules, check_dotted)
    unmapped = [prefix + ".".join(parts) for parts, row in rows.items() if row is OLD_KEY_UNMAPPED]
    if unmapped:
        raise ValueError(
            f"Unsupported {label} options: {', '.join(unmapped)}; "
            "they have no place in the new format, so move or delete them"
        )
    if not any(_get_config_path(config, parts) is not _MISSING for parts in rows):
        return config, None

    values = {
        parts: deepcopy(_get_config_path(config, parts) if row.value is _OLD_VALUE else row.value)
        for parts, row in rows.items()
        if row is not OLD_KEY_DROPPED
    }
    converted = deepcopy(config)
    for parts, row in rows.items():
        if row is OLD_KEY_DROPPED or not row.keep_old:
            parent = _get_config_path(converted, parts[:-1])
            if isinstance(parent, dict) and parts[-1] in parent:
                parent.pop(parts[-1])
                if drop_emptied:
                    _drop_emptied_parents(converted, parts[:-1])

    changes = []
    written = {}
    for parts, row in rows.items():
        old_name = prefix + ".".join(parts)
        present = _get_config_path(config, parts) is not _MISSING
        if row is OLD_KEY_DROPPED:
            changes.append(f"{old_name} (dropped)")
            continue
        _write_old_key_value(converted, old_name, row, values[parts], label, prefix, written)
        if present:
            changes.append(f"{old_name} -> {prefix}{'.'.join(row.new_path)}")
    return converted, message.replace("{keys}", ", ".join(changes))


def warn_old_keys(message):
    """Raise one ``FutureWarning`` with ``message`` and log the same text once.

    Under ``cvs run`` pytest captures a warning raised during test setup, so
    the log is what reaches the console and the run log. Does nothing when
    ``message`` is empty or ``None``.
    """
    if not message:
        return
    logger.warning(message)
    warnings.warn(message, FutureWarning, stacklevel=2)


# ---------- old-key rules for inference configs ----------
# Each builder returns a rule for ``resolve_old_keys``; a suite passes its own table.


def _old_section(config, name):
    value = config.get(name) if isinstance(config, dict) else None
    return value if isinstance(value, dict) else {}


def _old_threshold_cells(config):
    for cell_key, cell in _old_section(config, "thresholds").items():
        if cell_key != "accuracy" and isinstance(cell, dict):
            yield cell_key, cell


def _old_spec_rows(cell, old_prefix, new_prefix, kinds, names=None, quoted=False):
    rows = {}
    for metric, spec in cell.items():
        if not isinstance(spec, dict):
            continue
        new_metric = (names or {}).get(metric, metric)
        kind = spec.get("kind")
        if isinstance(kind, str) and kind in kinds:
            new_path = (*new_prefix, new_metric, "kind")
            rows[(*old_prefix, metric, "kind")] = OldKey(new_path, value=kinds[kind], conflict="replace")
        value = spec.get("value")
        if quoted and isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                continue
            rows[(*old_prefix, metric, "value")] = OldKey(
                (*new_prefix, new_metric, "value"), value=number, conflict="replace"
            )
    return rows


def old_cell_kind_rule(kinds, names=None):
    """Rewrite old threshold kinds in every threshold cell, such as ``max_ms`` to ``max``.

    ``names`` is the suite's old to new metric names: this rule then renames
    them too, as ``old_metric_name_rule`` does, so the kind lands on the
    renamed metric whichever order the rules run in.
    """

    def rule(config):
        rows = old_metric_name_rule(names)(config) if names else {}
        for cell_key, cell in _old_threshold_cells(config):
            prefix = ("thresholds", cell_key)
            rows.update(_old_spec_rows(cell, prefix, prefix, kinds, names))
        return rows

    return rule


def old_metric_name_rule(names):
    """Rename old metric names in every threshold cell; a cell that sets both names fails."""

    def rule(config):
        rows = {}
        for cell_key, cell in _old_threshold_cells(config):
            for old_name, new_name in names.items():
                if old_name in cell and new_name in cell:
                    raise ValueError(f"thresholds {cell_key} sets both {old_name} and {new_name}; keep {new_name}")
                if old_name in cell:
                    rows[("thresholds", cell_key, old_name)] = ("thresholds", cell_key, new_name)
        return rows

    return rule


def old_accuracy_rule(kinds=None):
    """Move an old threshold file's ``accuracy.<id>`` under ``accuracy.lm_eval``.

    Old ``kinds`` are rewritten, and a quoted value becomes a number as the old
    verdict code read it, with ``float``. A file already in the new layout is left alone.
    """

    def rule(config):
        accuracy = _old_section(_old_section(config, "thresholds"), "accuracy")
        rows = {}
        if set(accuracy) & set(ThresholdAccuracy.model_fields):
            return rows
        for task_id, cell in accuracy.items():
            if task_id.startswith("_"):
                continue
            old, new = ("thresholds", "accuracy", task_id), ("thresholds", "accuracy", "lm_eval", task_id)
            rows[old] = OldKey(new)
            if isinstance(cell, dict):
                rows.update(_old_spec_rows(cell, old, new, kinds or {}, quoted=True))
        return rows

    return rule


def keep_sweep_cells(raw, converted):
    """Put back every sweep cell an old-key conversion emptied and dropped.

    A sweep cell is a run even when it overrides nothing, but ``resolve_old_keys``
    drops a parent it empties, as when ``old_timeout_rule`` moves a cell's only key.
    """
    if converted is raw or not isinstance(raw.get("sweeps"), dict):
        return converted
    sweeps = converted.setdefault("sweeps", {})
    for cell_key in raw["sweeps"]:
        sweeps.setdefault(cell_key, {})
    return converted


def _old_whole(section_values, where, key, default):
    try:
        return int(section_values.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{where}.{key} must be a whole number of seconds or iterations") from None


def old_timeout_rule(new_path, keys, total, force=None, sweep_keys=frozenset()):
    """Convert old wait and poll keys into one ``timeouts`` total.

    ``keys`` are ``(section, key, default)`` triples, and ``total`` takes their
    values in that order and returns seconds; each key name appears once. The
    rule runs when the config holds any of the keys, or when ``force(config)``
    is true and the config holds some other old key, since ``resolve_old_keys``
    changes nothing without one. A sweep cell overriding one of ``sweep_keys``
    gets its own total, and the longest wins, since one total serves every
    cell; ``load_variant`` keeps a sweep cell the move empties.
    """
    names = [key for _section, key, _default in keys]
    if len(set(names)) != len(names):
        raise ValueError(f"old_timeout_rule needs distinct key names, got {names}")

    def rule(config):
        present = any(key in _old_section(config, section) for section, key, _default in keys)
        if not present and not (force and force(config)):
            return {}
        base = {key: _old_whole(_old_section(config, section), section, key, default) for section, key, default in keys}
        totals = [total(*base.values())]
        cell_rows = []
        sweeps = _old_section(config, "sweeps")
        for cell_key in sweeps if sweep_keys else ():
            cell = _old_section(sweeps, cell_key)
            overridden = sorted(set(sweep_keys) & set(cell))
            if not overridden:
                continue
            values = [_old_whole(cell, f"sweeps.{cell_key}", key, base[key]) for key in base]
            totals.append(total(*values))
            cell_rows.extend(("sweeps", cell_key, key) for key in overridden)
        row = OldKey(new_path, value=max(totals))
        rows = {f"{section}.{key}": row for section, key, _default in keys}
        rows.update({path: row for path in cell_rows})
        return rows

    return rule


# =============================================================================
# Preflight Check Configuration Schema
# =============================================================================


LEGACY_PREFLIGHT_RDMA_PATHS = {
    "node_check.gid_index": "connectivity_check.rdma.gid_index",
    "node_check.rdma_interfaces": "connectivity_check.rdma.interfaces",
}

PREFLIGHT_METADATA_PREFIXES = ("_comment", "_example")
# IB verbs MTU enum values (ibv_mtu), plus 0 to disable the active MTU threshold.
VALID_RDMA_ACTIVE_MTUS = (0, 256, 512, 1024, 2048, 4096)


def strip_preflight_metadata(value):
    """Remove documentation-only pseudo-fields before schema validation.

    Preflight JSON files conventionally carry ``_comment*`` and ``_example*``
    keys so that the files remain self-documenting. They are not runtime
    options. Strip only those reserved prefixes recursively, preserving strict
    rejection of every other unknown customer-facing option.
    """
    if isinstance(value, dict):
        return {
            key: strip_preflight_metadata(item)
            for key, item in value.items()
            if not (isinstance(key, str) and key.startswith(PREFLIGHT_METADATA_PREFIXES))
        }
    if isinstance(value, list):
        return [strip_preflight_metadata(item) for item in value]
    return value


def normalize_legacy_preflight_rdma_config(value):
    """Move the two deprecated node-check RDMA keys to their canonical block.

    Returns a deep-copied configuration and one consolidated warning message,
    or the original value and ``None`` when no legacy keys are present.
    Conflicting legacy and canonical values fail rather than silently choosing
    which RDMA inventory should be tested.
    """
    if any(_get_config_path(value, path.split(".")) is not _MISSING for path in LEGACY_PREFLIGHT_RDMA_PATHS):
        connectivity_check = value.get("connectivity_check", {})
        if not isinstance(connectivity_check, dict):
            raise ValueError(
                "preflight.connectivity_check must be an object when deprecated node_check RDMA options are used"
            )
        if not isinstance(connectivity_check.get("rdma", {}), dict):
            raise ValueError(
                "preflight.connectivity_check.rdma must be an object when deprecated node_check RDMA options are used"
            )
    return resolve_old_keys(
        value,
        LEGACY_PREFLIGHT_RDMA_PATHS,
        message=(
            "Deprecated preflight RDMA configuration detected: {keys}. "
            "Use the preflight.connectivity_check.rdma paths; legacy paths will be removed in a future release."
        ),
        label="preflight RDMA",
        prefix="preflight.",
        # Preflight output must match main: an emptied node_check stays, and dotted keys pass through.
        drop_emptied=False,
        check_dotted=False,
    )


def _preflight_section_has_values(section: dict) -> bool:
    if not isinstance(section, dict):
        return False
    return any(value not in (None, "") for value in section.values())


LEGACY_PREFLIGHT_NODE_SMOKE_SECTIONS = {
    "node_smoke": "node_smoke_tier1",
    "tier3_info": "node_smoke_tier3",
}


def _legacy_node_smoke_rule(config):
    rows = {}
    for legacy_key, canonical_key in LEGACY_PREFLIGHT_NODE_SMOKE_SECTIONS.items():
        if isinstance(config.get(legacy_key), dict) and not _preflight_section_has_values(config.get(canonical_key)):
            rows[legacy_key] = OldKey(canonical_key, keep_old=True, conflict="replace")
    return rows


def normalize_legacy_preflight_node_smoke_sections(value):
    """Copy legacy Node Smoke section names to their canonical tier keys.

    Returns a deep-copied configuration and one consolidated warning message,
    or the original value and ``None`` when no legacy keys need migration.
    Canonical sections win when both legacy and canonical blocks are populated.
    """
    return resolve_old_keys(
        value,
        {},
        rules=(_legacy_node_smoke_rule,),
        message=(
            "Deprecated preflight Node Smoke section name(s) detected: {keys}. "
            "Prefer node_smoke_tier1 and node_smoke_tier3 in new configs."
        ),
        prefix="preflight.",
    )


class PreflightParallelismConfig(BaseModel):
    """Legacy parallelism settings for preflight checks."""

    model_config = ConfigDict(extra="allow")

    parallel_group_size: int = Field(
        default=128,
        ge=2,
        le=512,
        description=("Legacy alias for RDMA grouping. Prefer connectivity_check.rdma.nodes_per_full_mesh_group."),
    )


class PreflightDebugConfig(BaseModel):
    """Debug and troubleshooting settings for preflight checks."""

    model_config = ConfigDict(extra="allow")

    scriptlet: bool = Field(
        default=False,
        description=(
            "Enable ScriptLet debug: preserve generated scripts/logs on remote nodes. "
            "For RDMA connectivity, also wraps each ibv_rc_pingpong server in strace with "
            "per-test traces under /tmp/preflight/strace_server_<iface>_<port>.log (expensive at scale)."
        ),
    )


class PreflightNodeCheckConfig(BaseModel):
    """Individual node validation settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Enable generic GPU node health and ROCm validation")
    gpus_per_node: int = Field(default=4, ge=1, description="Expected AMD GPU count on each node")
    expected_rocm_version: str = Field(default="6.2.0", description="Expected ROCm version across all cluster nodes")
    min_up_ports_per_gpu: Optional[int] = Field(
        default=None,
        ge=0,
        description=("Optional MI4XX fabric admission override; prefer connectivity_check.ifoe.min_up_ports_per_gpu"),
    )


class PreflightRdmaConfig(BaseModel):
    """RDMA connectivity testing settings."""

    model_config = ConfigDict(extra="allow")

    connectivity_mode: str = Field(default="basic", description="RDMA connectivity testing: basic, full_mesh, or skip")
    gid_index: str = Field(default="3", description="GID index to check on all RDMA interfaces (typically 3 for RoCE)")
    gid_type: str = Field(
        default="RoCE v2",
        description="Expected sysfs GID type (gid_attrs/types/<idx>) on every RDMA interface; 'any' disables the type check. Not enforced on InfiniBand link layers.",
    )
    interfaces: List[str] = Field(
        default_factory=lambda: ["rocep28s0", "rocep62s0", "rocep79s0", "rocep96s0"],
        min_length=1,
        description="RDMA device names checked for presence, GID consistency, and connectivity",
    )
    expected_nic_count: Optional[int] = Field(
        default=None,
        ge=1,
        description="Backend RDMA NICs that must be present and active on every node; must equal len(interfaces). Defaults to len(interfaces).",
    )
    mtu_check: bool = Field(
        default=True, description="Verify RDMA active MTU, and the netdev MTU on RoCE ports, on configured interfaces"
    )
    min_netdev_mtu: int = Field(
        default=4200,
        ge=0,
        le=65535,
        description="Minimum netdev MTU on RoCE ports; InfiniBand ports are exempt (0 disables)",
    )
    min_active_mtu: int = Field(
        default=4096, description="Minimum active_mtu from ibv_devinfo, RoCE or InfiniBand (0 disables)"
    )
    nodes_per_full_mesh_group: int = Field(
        default=128,
        ge=2,
        le=512,
        description=(
            "Number of nodes in each full-mesh partition group (2-512). "
            "Smaller groups use fewer resources per node but require more rounds."
        ),
    )
    parallel_group_size: int = Field(
        default=128,
        ge=2,
        le=512,
        description="Legacy alias for nodes_per_full_mesh_group.",
    )
    ibv_test_timeout: int = Field(
        default=90,
        ge=1,
        description="Timeout in seconds for RDMA connectivity tests using ibv_rc_pingpong",
    )
    ibv_test_port_range: str = Field(
        default="10000-50000", description="Port range for RDMA connectivity tests (format: start-end)"
    )
    inter_full_mesh_group_pairs_per_wave: str = Field(
        default="auto", description="Max ordered group-pairs per wave during inter-group testing ('auto' or integer)"
    )
    inter_group_wave_pairs: str = Field(
        default="auto",
        description="Legacy alias for inter_full_mesh_group_pairs_per_wave.",
    )
    prune_failure_threshold: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description=(
            "Round 1 (intra) prune before inter-group: prune nodes whose fraction of peers with ≥1 FAIL "
            "intra test is ≥ this value (default 0.5). Peers counted per distinct other node in the same partition group."
        ),
    )
    port_retry_max: int = Field(
        default=3,
        ge=0,
        le=10,
        description=(
            "After each ScriptLet wave (intra/inter), rerun only pairs whose logs show PORT_LISTEN_FAILED, "
            "up to this many extra batches with new TCP ports (default 3)."
        ),
    )
    port_retry_gap: int = Field(
        default=1000,
        ge=1,
        le=65535,
        description=(
            "When remapping ports for PORT_LISTEN_FAILED retries, start at (max port in batch) + this gap "
            "to reduce overlap with ephemeral ports."
        ),
    )
    exclude_failed_interface_nodes: str = Field(
        default="true",
        description=(
            "Legacy hint for reporting: preflight now prunes interface- and GID-failed nodes from the SSH "
            "host list before RDMA; interface failures are not run in the mesh regardless of this flag."
        ),
    )

    @field_validator('connectivity_mode')
    @classmethod
    def validate_connectivity_check(cls, v: str) -> str:
        """Validate RDMA connectivity check setting."""
        valid_modes = ['basic', 'full_mesh', 'skip']
        if v not in valid_modes:
            raise ValueError(f"connectivity_mode must be one of: {', '.join(valid_modes)}")
        return v

    @field_validator('min_active_mtu')
    @classmethod
    def validate_min_active_mtu(cls, v: int) -> int:
        if v not in VALID_RDMA_ACTIVE_MTUS:
            raise ValueError(f"min_active_mtu must be one of {', '.join(map(str, VALID_RDMA_ACTIVE_MTUS))}")
        return v

    @field_validator('ibv_test_port_range')
    @classmethod
    def validate_port_range(cls, v: str) -> str:
        """Validate port range format."""
        try:
            start, end = map(int, v.split('-'))
            if start >= end or start < 1024 or end > 65535:
                raise ValueError("Invalid port range")
        except (ValueError, AttributeError):
            raise ValueError("ibv_test_port_range must be in format 'start-end' with valid port numbers")
        return v


class PreflightL2PingConfig(BaseModel):
    """Small customer-facing IFoE L2 ping policy."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable the mandatory IFoE L2 connectivity gate")
    pings_per_port: int = Field(default=3, ge=1, description="Ping samples per selected IFoE port pair")
    loss_threshold_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Maximum tolerated packet loss percentage per traffic type",
    )
    ping_timeout: int = Field(
        default=600,
        ge=30,
        description="PSSH read timeout in seconds for each afmctl ping invocation",
    )


class PreflightTransferBenchConfig(BaseModel):
    """Small customer-facing TransferBench preflight policy."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable the mandatory TransferBench preflight gate")
    scope: str = Field(default="node", description="node for independent runs or cluster for one multi-rank run")
    profile: str = Field(default="smoketest", description="CVS-supported TransferBench validation profile")
    message_sizes: List[str] = Field(
        default_factory=lambda: ["1K", "16M"],
        min_length=1,
        description="Message sizes exercised by the selected profile",
    )
    iterations: int = Field(default=2, ge=1, description="Validated iterations per test and message size")
    warmup_iterations: int = Field(default=0, ge=0, description="Warmup iterations before validation")

    @field_validator('scope')
    @classmethod
    def validate_transferbench_scope(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in ('node', 'cluster'):
            raise ValueError("TransferBench scope must be one of: node, cluster")
        return normalized

    @field_validator('profile')
    @classmethod
    def validate_transferbench_profile(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized != 'smoketest':
            raise ValueError("TransferBench profile must be a CVS-supported profile: smoketest")
        return normalized

    @field_validator('message_sizes')
    @classmethod
    def validate_transferbench_message_sizes(cls, value: List[str]) -> List[str]:
        normalized = [str(size).strip() for size in value]
        if any(not size for size in normalized):
            raise ValueError("TransferBench message_sizes entries must not be empty")
        return normalized


class PreflightIfoeConfig(BaseModel):
    """MI4XX IFoE admission and data-path checks."""

    model_config = ConfigDict(extra="forbid")

    fabric_checks: bool = Field(
        default=False,
        description="Enable MI4XX AIFM, AFM, vPOD, station-mask, and IFoE port admission",
    )
    min_up_ports_per_gpu: int = Field(
        default=2,
        ge=0,
        description="Minimum enabled IFoE ports each GPU's station mask must report; "
        "default 2 (one station) fails an un-provisioned fabric, 0 admits it for diagnostics",
    )
    reject_partial_stations: bool = Field(
        default=False,
        description="Fail when a station mask has a half station (nibble 3 or c); "
        "off by default because some platforms program half stations on purpose",
    )
    allow_disabled_stations: bool = Field(
        default=True,
        description="Allow station masks that intentionally disable ports",
    )
    expected_station_masks: Dict[str, str] = Field(
        default_factory=dict,
        description="Optional per-GPU BDF expected 18-nibble station masks",
    )
    require_uniform_station_mask: bool = Field(
        default=False,
        description="Require identical station masks across all GPUs on a node",
    )
    agent_process_name: str = Field(
        default="inb-node-agent",
        description="Process name checked for the AIFM in-band node agent",
    )
    aifm_mode: Literal["inband", "sideband"] = Field(
        default="inband",
        description="How AIFM programs the scale-up fabric: 'inband' (default; the node agent named by "
        "agent_process_name must be running on each host) or 'sideband' (AIFM runs out of band, so no host "
        "agent exists and the probe is skipped)",
    )
    l2ping: PreflightL2PingConfig = Field(
        default_factory=PreflightL2PingConfig,
        description="Strict IFoE L2 connectivity admission",
    )
    transferbench: PreflightTransferBenchConfig = Field(
        default_factory=PreflightTransferBenchConfig,
        description="TransferBench IFoE data-path validation",
    )


class PreflightConnectivityCheckConfig(BaseModel):
    """Connectivity check settings by protocol."""

    model_config = ConfigDict(extra="allow")

    rdma: PreflightRdmaConfig = Field(default_factory=PreflightRdmaConfig, description="RDMA connectivity settings")
    ifoe: PreflightIfoeConfig = Field(default_factory=PreflightIfoeConfig, description="IFoE connectivity settings")


class PreflightNodeSmokeConfig(BaseModel):
    """Primus node_smoke settings (primus-cli direct -- node_smoke)."""

    model_config = ConfigDict(extra="allow")

    connectivity_mode: str = Field(
        default="run",
        description="Primus node_smoke mode: 'run' (default; host/GPU/RDMA roll-call) or 'skip'",
    )
    auto_setup: bool = Field(
        default=True,
        description="Clone/update Primus and prepare venv on each node before node_smoke",
    )
    setup_timeout: int = Field(default=600, ge=60, description="SSH timeout in seconds for Primus auto_setup")
    force_reclone: bool = Field(
        default=False,
        description="Remove primus_dir and clone fresh on every run (destructive)",
    )
    shared_install: bool = Field(
        default=True,
        description=(
            "When true (default), clone and venv setup run only on the first reachable node; "
            "other nodes wait for the shared NFS home install. Set false only if each node has "
            "a local primus_dir/venv_activate path."
        ),
    )
    pip_install_mode: str = Field(
        default="minimal",
        description="Venv deps: minimal (torch and numpy), requirements, or skip",
    )
    torch_pip_index_url: str = Field(
        default="https://download.pytorch.org/whl/rocm7.2",
        description=(
            "PyTorch ROCm wheel index URL for minimal pip_install_mode. "
            "An importable torch is reinstalled when its HIP major.minor does not match "
            "the rocm<major>.<minor> in this URL."
        ),
    )
    primus_git_url: str = Field(
        default="https://github.com/AMD-AIG-AIMA/Primus.git",
        description="Primus repository URL for auto_setup clone",
    )
    primus_git_branch: str = Field(
        default="dev/preflight-direct-test",
        description="Git branch to checkout during auto_setup",
    )
    primus_git_recurse_submodules: bool = Field(
        default=False,
        description="Clone git submodules during auto_setup (not required for node_smoke)",
    )
    primus_dir: str = Field(
        default="/home/{user-id}/INSTALL/Primus",
        description="Path to cloned Primus repo under the user's home directory (required when connectivity_mode is 'run')",
    )
    venv_activate: str = Field(
        default="/home/{user-id}/envs/preflight/.venv/bin/activate",
        description="Path to Python venv activate script on each node (required when connectivity_mode is 'run')",
    )
    venv_python: str = Field(
        default="",
        description=(
            "Python interpreter on each node that creates the venv (name on PATH or absolute path, "
            "e.g. python3.12). Empty uses python3 and keeps an existing venv. When set, a venv built by "
            "a different Python major.minor is removed and recreated."
        ),
    )
    gpus_per_node: int = Field(default=8, ge=1, description="GPUs per node for node_smoke")
    master_port: int = Field(default=1234, ge=1024, le=65535, description="Distributed master port for node_smoke")
    dump_path: str = Field(
        default="",
        description="Per-node dump directory for smoke JSON (default: <artifacts_root_dir>/node_smoke)",
    )
    expected_rdma_nics: Optional[int] = Field(
        default=None,
        ge=1,
        description="Hard-fail when training RDMA NIC count differs; defaults to connectivity_check.rdma.expected_nic_count, then len(connectivity_check.rdma.interfaces)",
    )
    ulimit_l_min_gb: float = Field(default=32.0, ge=0, description="Minimum RLIMIT_MEMLOCK in GiB (0 disables)")
    shm_min_gb: float = Field(default=8.0, ge=0, description="Minimum /dev/shm size in GiB (0 disables)")
    skip_dmesg: bool = Field(default=False, description="Skip dmesg error scan (e.g. unprivileged containers)")
    allow_foreign_procs: bool = Field(
        default=False,
        description="Do not FAIL nodes with foreign GPU processes (still reported)",
    )
    allowed_procs: str = Field(
        default="gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter",
        description="Comma-separated process names allowed to hold GPUs",
    )
    require_tools: str = Field(
        default="",
        description="Comma-separated CLI tools that must exist in PATH (empty = warn only)",
    )
    nccl_socket_ifname: str = Field(
        default="",
        description="NCCL_SOCKET_IFNAME for node_smoke Tier 2; required on nodes with more than one IP interface (empty logs a warning when tier2_perf is true unless cluster env_vars sets it)",
    )
    gloo_socket_ifname: str = Field(
        default="", description="GLOO_SOCKET_IFNAME override (defaults to nccl_socket_ifname)"
    )
    nccl_ib_hca: str = Field(default="", description="NCCL_IB_HCA override (defaults to node_check.rdma_interfaces)")
    nccl_ib_gid_index: Optional[int] = Field(
        default=None,
        description="NCCL_IB_GID_INDEX override (defaults to node_check.gid_index)",
    )
    rdma_nic_allowlist: str = Field(
        default="",
        description="Training NIC allowlist for node_smoke (defaults to node_check.rdma_interfaces)",
    )
    ssh_timeout: int = Field(default=300, ge=30, description="SSH timeout in seconds for each node_smoke run")
    tier2_perf: bool = Field(
        default=True,
        description=(
            "Enable Primus node_smoke Tier 2 perf sanity (--tier2-perf): "
            "8192³ GEMM TFLOPS floor, HBM D2D bandwidth, local multi-GPU RCCL all-reduce"
        ),
    )
    gemm_tflops_min: float = Field(
        default=600.0,
        ge=0,
        description="Tier 2 large GEMM TFLOPS floor (--gemm-tflops-min); used when tier2_perf is true",
    )
    hbm_gbs_min: float = Field(
        default=2000.0,
        ge=0,
        description="Tier 2 HBM device-to-device bandwidth floor in GB/s (--hbm-gbs-min)",
    )
    rccl_gbs_min: float = Field(
        default=100.0,
        ge=0,
        description="Tier 2 local multi-GPU RCCL all-reduce bandwidth floor in GB/s (--rccl-gbs-min)",
    )
    rccl_size_mb: int = Field(
        default=64,
        ge=1,
        description="Tier 2 local RCCL all-reduce message size in MB (--rccl-size-mb)",
    )
    rccl_timeout_sec: int = Field(
        default=120,
        ge=30,
        description="Tier 2 local RCCL all-reduce hard timeout in seconds (--rccl-timeout-sec)",
    )
    extra_args: List[str] = Field(
        default_factory=list,
        description="Additional node_smoke CLI flags forwarded to primus-cli",
    )

    @field_validator("connectivity_mode")
    @classmethod
    def validate_node_smoke_mode(cls, v: str) -> str:
        valid_modes = ["run", "skip"]
        if v not in valid_modes:
            raise ValueError(f"node_smoke.connectivity_mode must be one of: {', '.join(valid_modes)}")
        return v


class PreflightReportingConfig(BaseModel):
    """Report generation and output settings."""

    model_config = ConfigDict(extra="allow")

    generate_html_report: bool = Field(default=True, description="Whether to generate HTML report")
    artifacts_root_dir: str = Field(
        default="/tmp/preflight",
        description=(
            "Root directory for preflight artifacts. HTML report output and RDMA full_mesh ScriptLet logs use "
            "<artifacts_root_dir>/rdma_connectivity_workspace/<session>/<round>/ on each node (NFS-friendly)."
        ),
    )
    generate_rdma_pairs_csv: bool = Field(
        default=True,
        description="If true, write preflight_report_*_rdma_pairs.csv beside the HTML report (failed pairs only)",
    )


class PreflightConfigFile(BaseModel):
    """
    Schema for preflight check configuration file.

    Uses nested structure organized by execution phase for better organization.
    """

    model_config = ConfigDict(extra="allow")  # Allow comment fields

    parallelism: PreflightParallelismConfig = Field(
        default_factory=PreflightParallelismConfig, description="Parallel execution settings"
    )
    debug: PreflightDebugConfig = Field(
        default_factory=PreflightDebugConfig, description="Debug and troubleshooting options"
    )
    node_check: PreflightNodeCheckConfig = Field(
        default_factory=PreflightNodeCheckConfig, description="Individual node validation settings"
    )
    connectivity_check: PreflightConnectivityCheckConfig = Field(
        default_factory=PreflightConnectivityCheckConfig, description="Inter-node connectivity tests"
    )
    node_smoke: PreflightNodeSmokeConfig = Field(
        default_factory=PreflightNodeSmokeConfig, description="Primus node_smoke checks"
    )
    reporting: PreflightReportingConfig = Field(
        default_factory=PreflightReportingConfig, description="Report generation and output settings"
    )

    @model_validator(mode="before")
    @classmethod
    def reject_flat_preflight_checks(cls, value):
        if not isinstance(value, dict):
            return value
        cleaned = strip_preflight_metadata(value)
        removed = sorted(set(cleaned) & {"node_health", "l2ping", "transferbench"})
        if removed:
            raise ValueError(
                "Unsupported flat preflight block(s): "
                + ", ".join(removed)
                + "; use node_check and connectivity_check.ifoe"
            )
        normalized, warning_message = normalize_legacy_preflight_rdma_config(cleaned)
        if warning_message:
            warnings.warn(warning_message, FutureWarning, stacklevel=2)
        normalized, smoke_warning = normalize_legacy_preflight_node_smoke_sections(normalized)
        if smoke_warning:
            warnings.warn(smoke_warning, FutureWarning, stacklevel=2)
        return normalized

    @model_validator(mode="after")
    def validate_fabric_prerequisites(self):
        if self.connectivity_check.ifoe.fabric_checks and not self.node_check.enabled:
            raise ValueError("connectivity_check.ifoe.fabric_checks requires node_check.enabled=true")
        return self


# =============================================================================
# Host readiness (host_configs_cvs) configuration
# =============================================================================


HOST_KERNEL_REQUIRED_DEFAULT = [
    "pci=realloc=off",
    "iommu=pt",
    "numa_balancing=disable",
]
HOST_KERNEL_OPTIONAL_DEFAULT = [
    "pci=bfsort",
    "modprobe.blacklist=amdgpu",
]
HOST_KERNEL_REQUIRED_INTEL_DEFAULT = ["intel_iommu=on"]
HOST_KERNEL_DRIFT_IGNORE_DEFAULT = [
    "BOOT_IMAGE",
    "BOOTIF",
    "ip",
    "root",
    "rootflags",
    "resume",
    "resume_offset",
    "initrd",
    "rd.luks.uuid",
    "rd.lvm.lv",
    "rd.md.uuid",
    "cryptdevice",
    "ostree",
]
HOST_ENV_REQUIRED_DEFAULT = {"HIP_FORCE_DEV_KERNARG": "1", "HSA_OVERRIDE_CPU_AFFINITY_DEBUG": "0"}
HOST_RDMA_MODULES_DEFAULT = ["ib_core", "ib_uverbs", "rdma_ucm", "rdma_cm"]
HOST_IDLE_ALLOWED_PROCS_DEFAULT = "gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter"

_HOST_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HOST_MODULE_RE = re.compile(r"^[A-Za-z0-9_]+$")
# The paths go into a shell command, so only characters that need no quoting are accepted.
_HOST_PATH_RE = re.compile(r"^/[A-Za-z0-9_./@+-]*$")


_HostReadinessSection = create_model(
    "_HostReadinessSection",
    __base__=_Forbid,
    enabled=(StrictBool, Field(default=True, description="Run this check; false reports its test as skipped")),
    on_mismatch=(
        Literal["fail", "warn"],
        Field(
            default="fail",
            description="fail makes a configuration gap a node failure; warn records it as a warning",
        ),
    ),
)

_HostDriftSection = create_model(
    "_HostDriftSection",
    __base__=_HostReadinessSection,
    drift=(
        Literal["warn", "fail", "off"],
        Field(
            default="warn",
            description="How a difference from the other nodes is reported; off disables the comparison",
        ),
    ),
)


def _check_tokens(cls, tokens):
    for token in tokens:
        if not token or any(ch.isspace() for ch in token) or token.startswith("="):
            raise ValueError(f"'{token}' is not a kernel parameter token")
    return tokens


HostKernelParamsConfig = create_model(
    "HostKernelParamsConfig",
    __base__=_HostDriftSection,
    __validators__={
        "_check_tokens": field_validator("required", "required_intel", "required_amd", "optional", "forbidden")(
            _check_tokens
        )
    },
    required=(List[str], Field(default_factory=lambda: list(HOST_KERNEL_REQUIRED_DEFAULT))),
    required_intel=(List[str], Field(default_factory=lambda: list(HOST_KERNEL_REQUIRED_INTEL_DEFAULT))),
    required_amd=(List[str], Field(default_factory=list)),
    optional=(
        List[str],
        Field(
            default_factory=lambda: list(HOST_KERNEL_OPTIONAL_DEFAULT),
            description="Tokens that should be on the command line; a missing one is a warning and never fails the node",
        ),
    ),
    forbidden=(List[str], Field(default_factory=list)),
    drift_ignore=(
        List[str],
        Field(
            default_factory=lambda: list(HOST_KERNEL_DRIFT_IGNORE_DEFAULT),
            description="Command line keys that legitimately differ per node and are left out of the drift comparison",
        ),
    ),
)


HostOsTuningConfig = create_model(
    "HostOsTuningConfig",
    __base__=_HostDriftSection,
    __validators__={"_check_tokens": field_validator("max_cstate_params")(_check_tokens)},
    disable_idle_states_from=(
        Optional[int],
        Field(default=2, ge=0, description="CPU idle states at this index or deeper must be disabled; null skips"),
    ),
    max_cstate_params=(
        List[str],
        Field(
            default_factory=list,
            description="Kernel parameters that cap the C-state, for example processor.max_cstate=1",
        ),
    ),
    cpu_governor=(
        Optional[str],
        Field(default=None, min_length=1, description="Governor every CPU must use; null does not check it"),
    ),
)


def _stringify_env_values(cls, values):
    if isinstance(values, dict):
        return {
            name: str(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value
            for name, value in values.items()
        }
    return values


def _check_env_names(cls, values):
    for name in values:
        if not _HOST_ENV_NAME_RE.match(name):
            raise ValueError(f"'{name}' is not a valid environment variable name")
    return values


def _check_env_sources(cls, sources):
    for path in sources:
        if not _HOST_PATH_RE.match(path):
            raise ValueError(f"'{path}' must be an absolute path without spaces or shell characters")
    return sources


def _check_env_disjoint(self):
    both = sorted(set(self.required) & set(self.optional))
    if both:
        raise ValueError(f"{', '.join(both)} cannot be in both required and optional")
    return self


HostEnvConfig = create_model(
    "HostEnvConfig",
    __base__=_HostDriftSection,
    __validators__={
        "_stringify_env_values": field_validator("required", "optional", mode="before")(_stringify_env_values),
        "_check_env_names": field_validator("required", "optional")(_check_env_names),
        "_check_env_sources": field_validator("sources")(_check_env_sources),
        "_check_env_disjoint": model_validator(mode="after")(_check_env_disjoint),
    },
    required=(
        Dict[str, str],
        Field(
            default_factory=lambda: dict(HOST_ENV_REQUIRED_DEFAULT),
            description="Variable names and the value each must have in the sources",
        ),
    ),
    optional=(
        Dict[str, str],
        Field(
            default_factory=dict,
            description="Variables that should have this value; a missing or different one is a warning and never fails the node",
        ),
    ),
    sources=(
        List[str],
        Field(
            default_factory=lambda: ["/etc/environment"],
            description="Files, or directories whose *.sh files are read, that set the variables",
        ),
    ),
    check_session=(
        StrictBool,
        Field(default=True, description="Also compare the value a remote command sees; skipped under SPUR and Slurm"),
    ),
)


HostIdleTempLimits = create_model(
    "HostIdleTempLimits",
    __base__=_Forbid,
    hotspot=(Optional[float], Field(default=85, ge=0, description="Hotspot ceiling in C; null ignores the sensor")),
    mem=(Optional[float], Field(default=85, ge=0, description="Memory ceiling in C; null ignores the sensor")),
    edge=(Optional[float], Field(default=85, ge=0, description="Edge ceiling in C; null ignores the sensor")),
)

HostIdleStateConfig = create_model(
    "HostIdleStateConfig",
    __base__=_HostReadinessSection,
    samples=(int, Field(default=3, ge=1, description="Number of amd-smi samples")),
    interval_sec=(float, Field(default=2, ge=0, description="Seconds between samples")),
    gfx_util_max_pct=(float, Field(default=5, ge=0, le=100, description="GFX utilization ceiling, lowest sample")),
    mem_util_max_pct=(float, Field(default=5, ge=0, le=100, description="Memory utilization ceiling, lowest sample")),
    vram_used_max_pct=(float, Field(default=5, ge=0, le=100, description="VRAM used ceiling, lowest sample")),
    temp_max_c=(
        Optional[HostIdleTempLimits],
        Field(default_factory=HostIdleTempLimits, description="Temperature ceilings, highest sample; null ignores all"),
    ),
    allowed_procs=(
        str,
        Field(
            default=HOST_IDLE_ALLOWED_PROCS_DEFAULT, description="Comma-separated process names allowed to hold a GPU"
        ),
    ),
    fail_on_gpu_processes=(
        StrictBool,
        Field(default=True, description="Fail on a GPU process outside allowed_procs"),
    ),
)

HostSkuProfile = create_model(
    "HostSkuProfile",
    __base__=_Forbid,
    name=(str, Field(min_length=1)),
    nodes=(List[str], Field(default_factory=list)),
    dmi_product_name=(Optional[str], None),
    cpu_sockets=(Optional[int], Field(default=None, ge=0)),
    min_cpu_cores=(Optional[int], Field(default=None, ge=0)),
    dimm_count=(Optional[int], Field(default=None, ge=0)),
    dimm_size_gb=(Optional[float], Field(default=None, ge=0)),
    nvme_count=(Optional[int], Field(default=None, ge=0)),
    nvme_min_size_gb=(Optional[float], Field(default=None, ge=0)),
    frontend_nic_count=(Optional[int], Field(default=None, ge=0)),
    frontend_nic_interfaces=(Optional[List[str]], None),
    min_ram_gb=(Optional[float], Field(default=None, ge=0)),
)


def _check_sku_profiles(self):
    names = [profile.name for profile in self.sku_profiles]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"sku_profiles has duplicate profile name(s): {', '.join(duplicates)}")
    listed = {}
    for profile in self.sku_profiles:
        for node in profile.nodes:
            if node in listed and listed[node] != profile.name:
                raise ValueError(f"node {node} is listed in profiles {listed[node]} and {profile.name}")
            listed[node] = profile.name
    if self.default_profile and self.default_profile not in names:
        raise ValueError(f"default_profile '{self.default_profile}' does not name a profile in sku_profiles")
    return self


HostInventoryConfig = create_model(
    "HostInventoryConfig",
    __base__=_HostDriftSection,
    __validators__={"_check_sku_profiles": model_validator(mode="after")(_check_sku_profiles)},
    default_profile=(
        Optional[str],
        Field(default=None, description="Profile for nodes no other rule matches; must name a profile"),
    ),
    sku_profiles=(
        List[HostSkuProfile],
        Field(default_factory=list, description="Expected hardware per node group; empty records the inventory only"),
    ),
    export_json=(StrictBool, Field(default=True, description="Write the inventory of every node as JSON")),
)

HostLimitsConfig = create_model(
    "HostLimitsConfig",
    __base__=_Forbid,
    memlock=(Optional[Literal["unlimited"]], Field(default="unlimited", description="null skips memlock")),
    nofile_min=(Optional[int], Field(default=1048576, ge=0, description="null skips nofile")),
)

HostRocmLibDepsConfig = create_model(
    "HostRocmLibDepsConfig",
    __base__=_Forbid,
    enabled=(StrictBool, False),
    max_depth=(int, Field(default=2, ge=1)),
    timeout_sec=(int, Field(default=120, ge=1)),
)


def _check_rdma_modules(cls, modules):
    for module in modules:
        if not _HOST_MODULE_RE.match(module):
            raise ValueError(f"'{module}' is not a kernel module name")
    return modules


def _check_rocm_path(cls, path):
    if not _HOST_PATH_RE.match(path):
        raise ValueError("rocm_path must be an absolute path without spaces or shell characters")
    return path


HostPlatformExtrasConfig = create_model(
    "HostPlatformExtrasConfig",
    __base__=_HostReadinessSection,
    __validators__={
        "_check_rdma_modules": field_validator("rdma_modules")(_check_rdma_modules),
        "_check_rocm_path": field_validator("rocm_path")(_check_rocm_path),
    },
    large_bar=(StrictBool, True),
    atomic_ops=(StrictBool, True),
    cwsr_enable=(
        Optional[int],
        Field(default=None, ge=0, description="null records the value and does not compare"),
    ),
    limits=(
        Optional[HostLimitsConfig],
        Field(default_factory=HostLimitsConfig, description="null skips both limits"),
    ),
    rdma_modules=(List[str], Field(default_factory=lambda: list(HOST_RDMA_MODULES_DEFAULT))),
    rocm_lib_deps=(HostRocmLibDepsConfig, Field(default_factory=HostRocmLibDepsConfig)),
    rocm_path=(str, "/opt/rocm"),
)


HOST_READINESS_SECTION_MODELS = {
    "idle_state": HostIdleStateConfig,
    "kernel_params": HostKernelParamsConfig,
    "os_tuning": HostOsTuningConfig,
    "env": HostEnvConfig,
    "inventory": HostInventoryConfig,
    "platform_extras": HostPlatformExtrasConfig,
}


def validate_config_file(
    config_path: Union[str, Path], config_type: str = "auto"
) -> Union[
    ClusterConfigFile,
    PytorchXditWanConfigFile,
    PytorchXditFluxConfigFile,
    PytorchXditUnifiedConfigFile,
    PreflightConfigFile,
]:
    """
    Load and validate a configuration file.

    Args:
        config_path: Path to configuration file (YAML or JSON)
        config_type: Type of config - "aorta", "cluster", "pytorch_xdit_wan", "pytorch_xdit_flux", "preflight", or "auto" (detect from content)

    Returns:
        Validated Pydantic model

    Raises:
        ValueError: If config is invalid with detailed error message
        FileNotFoundError: If config file doesn't exist
    """
    import json
    import yaml

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Load file
    with open(config_path) as f:
        if config_path.suffix in ('.yaml', '.yml'):
            raw_config = yaml.safe_load(f)
        else:
            raw_config = json.load(f)

    if raw_config is None:
        raise ValueError(f"Configuration file is empty: {config_path}")

    # Determine config type
    if config_type == "auto":
        if "node_dict" in raw_config:
            config_type = "cluster"
        elif "preflight" in raw_config:
            config_type = "preflight"
        elif "aorta_path" in raw_config:
            config_type = "aorta"
        elif is_pytorch_xdit_unified_config(raw_config):
            config_type = "pytorch_xdit_unified"
        elif "config" in raw_config and "benchmark_params" in raw_config:
            # Check if it's a pytorch_xdit config (WAN or Flux)
            config_section = raw_config.get("config", {})
            benchmark_section = raw_config.get("benchmark_params", {})

            # Detect Flux: check for flux1_dev_t2i in benchmark_params or FLUX in model_repo
            if "flux1_dev_t2i" in benchmark_section or "FLUX" in config_section.get("model_repo", ""):
                config_type = "pytorch_xdit_flux"
            # Detect WAN: check for wan22_i2v_a14b in benchmark_params or Wan in model_repo
            elif "wan22_i2v_a14b" in benchmark_section or "Wan" in config_section.get("model_repo", ""):
                config_type = "pytorch_xdit_wan"
            else:
                # Generic pytorch_xdit - default to WAN for backward compatibility
                config_type = "pytorch_xdit_wan"
        else:
            raise ValueError(
                f"Cannot auto-detect config type for {config_path}. "
                f"Specify config_type='aorta', config_type='cluster', config_type='pytorch_xdit_unified', "
                f"config_type='pytorch_xdit_wan', config_type='pytorch_xdit_flux', or config_type='preflight'"
            )

    # Validate with appropriate schema
    try:
        if config_type == "cluster":
            return ClusterConfigFile.model_validate(raw_config)
        elif config_type == "preflight":
            # Extract preflight section for validation
            if "preflight" in raw_config:
                return PreflightConfigFile.model_validate(raw_config["preflight"])
            else:
                raise ValueError("Preflight config must contain 'preflight' section")
        elif config_type == "aorta":
            from cvs.lib.benchmark.aorta.aorta_config_loader import load_training_variant

            return load_training_variant(config_path, {})
        elif config_type == "pytorch_xdit_wan":
            return PytorchXditWanConfigFile.model_validate(raw_config)
        elif config_type == "pytorch_xdit_flux":
            return PytorchXditFluxConfigFile.model_validate(raw_config)
        elif config_type == "pytorch_xdit_unified":
            return PytorchXditUnifiedConfigFile.model_validate(raw_config)
        else:
            raise ValueError(f"Unknown config_type: {config_type}")
    except ValidationError as e:
        problems = "\n".join(f"  {line}" for line in validation_problem_lines(e))
        raise ValueError(f"Invalid configuration in {config_path}:\n{problems}") from None
    except Exception as e:
        # Re-raise with file context
        raise ValueError(f"Invalid configuration in {config_path}:\n{e}") from e
