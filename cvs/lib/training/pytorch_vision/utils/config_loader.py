"""Typed configuration for the PyTorch Vision training suite."""

import re
import warnings
from collections import Counter

from pydantic import (
    Field,
    StrictBool,
    StrictInt,
    TypeAdapter,
    ValidationError,
    create_model,
    field_validator,
    model_validator,
)

from cvs.lib.training.pytorch_vision.utils.metrics import (
    GATED_METRICS,
    HARNESSES,
    METRIC_PREFIX,
    METRIC_UNITS,
    QUALITY_METRICS,
    TASKS,
    TRAIN_5K_LOSS_STEPS,
    unproducible_metrics,
)
from cvs.lib.utils.config_loader import BaseVariantConfig, _Forbid, substitute_config
from cvs.lib.utils.placeholders import find_placeholders
from cvs.parsers.schemas import FiniteNumber, _printable_key


_ALLOWED_GPU_NAMES = ("MI300X", "MI325X", "MI355X")

RUN_MODES = (
    "smoke",
    "perf",
    "train_5k",
    "finetune",
    "train_to_accuracy",
)
LONG_RUN_MODES = {"train_to_accuracy"}


LossCurveConfig = create_model(
    "LossCurveConfig",
    __base__=_Forbid,
    enabled=(bool, True),
    sample_every_steps=(int, Field(default=1, ge=1)),
    minimum_points=(int, Field(default=2, ge=2)),
    require_decrease=(bool, True),
)


def _convergence_validate_target(self):
    if self.enabled and all(t is None for t in (self.target_top1_pct, self.target_eval_loss, self.target_train_loss)):
        raise ValueError("enabled convergence tracking requires a target")
    return self


ConvergenceConfig = create_model(
    "ConvergenceConfig",
    __base__=_Forbid,
    __validators__={
        "_validate_target": model_validator(mode="after")(_convergence_validate_target),
    },
    enabled=(bool, False),
    stop_when_reached=(bool, False),
    target_top1_pct=(float, Field(default=None, ge=0, le=100)),
    target_eval_loss=(float, Field(default=None, gt=0)),
    # Checked at every sampled training step rather than at eval cadence, so
    # convergence is measurable in a short run and without evaluation.
    target_train_loss=(float, Field(default=None, gt=0)),
)


def _scaling_baseline_validate_parity(self):
    if (self.accuracy_metric is None) != (self.accuracy_value is None):
        raise ValueError("scaling_baseline.accuracy_metric and accuracy_value must be set together")
    if self.accuracy_metric is not None and self.accuracy_metric not in QUALITY_METRICS:
        raise ValueError(f"scaling_baseline.accuracy_metric must be one of {sorted(QUALITY_METRICS)}")
    return self


# Reference (typically single-node) throughput for scaling-efficiency %.
#
#     ``images_per_sec_total`` is the TOTAL images/sec measured on a prior run of
#     ``num_nodes`` nodes, sourced from that run's results.json. Scaling
#     efficiency % = throughput_N / ((N / num_nodes) * images_per_sec_total) * 100.
#
#     Leave ``images_per_sec_total`` at 0.0 to disable the metric; it then reports
#     record-only rather than gating on an uncalibrated baseline.
ScalingBaselineConfig = create_model(
    "ScalingBaselineConfig",
    __base__=_Forbid,
    __validators__={
        "_validate_parity": model_validator(mode="after")(_scaling_baseline_validate_parity),
    },
    images_per_sec_total=(float, Field(default=0.0, ge=0)),
    num_nodes=(int, Field(default=1, gt=0)),
    # Scale parity: the quality metric (top1_accuracy_pct, map_50_95_pct,
    # miou_pct, vlm_benchmark_score_pct, ...) and its value on the reference run.
    accuracy_metric=(str, None),
    accuracy_value=(float, None),
)


def _accuracy_validate_targets(self):
    if (
        self.target_top1_pct is not None
        and self.target_top5_pct is not None
        and self.target_top1_pct > self.target_top5_pct
    ):
        raise ValueError("accuracy target_top1_pct cannot exceed target_top5_pct")
    return self


AccuracyConfig = create_model(
    "AccuracyConfig",
    __base__=_Forbid,
    __validators__={
        "_validate_targets": model_validator(mode="after")(_accuracy_validate_targets),
    },
    target_top1_pct=(float, Field(default=None, ge=0, le=100)),
    target_top5_pct=(float, Field(default=None, ge=0, le=100)),
)


def _lr_schedule_validate_schedule(self):
    if len(set(self.milestones_epochs)) != len(self.milestones_epochs):
        raise ValueError("lr_schedule.milestones_epochs must not contain duplicates")
    if any(b <= a for a, b in zip(self.milestones_epochs, self.milestones_epochs[1:])):
        raise ValueError("lr_schedule.milestones_epochs must be strictly increasing")
    if self.name == "constant" and (self.warmup_epochs or self.milestones_epochs):
        raise ValueError("constant lr_schedule cannot define warmup or milestones")
    if self.name == "multistep" and not self.milestones_epochs:
        raise ValueError("multistep lr_schedule requires milestones_epochs")
    return self


LearningRateScheduleConfig = create_model(
    "LearningRateScheduleConfig",
    __base__=_Forbid,
    __validators__={
        "_validate_schedule": model_validator(mode="after")(_lr_schedule_validate_schedule),
    },
    name=(str, Field(default='constant', pattern=r"^(constant|multistep)$")),
    warmup_epochs=(int, Field(default=0, ge=0)),
    milestones_epochs=(list[int], Field(default_factory=list)),
    gamma=(float, Field(default=0.1, gt=0, le=1)),
)


def _codecarbon_validate_required(self):
    if self.required and not self.enabled:
        raise ValueError("codecarbon.required=true requires codecarbon.enabled=true")
    return self


CodeCarbonConfig = create_model(
    "CodeCarbonConfig",
    __base__=_Forbid,
    __validators__={
        "_validate_required": model_validator(mode="after")(_codecarbon_validate_required),
    },
    enabled=(bool, False),
    required=(bool, False),
    version=(str, Field(default='3.2.4', pattern=r"^(3\.2\.4)$")),
    tracker=(str, Field(default='amdsmi', pattern=r"^(amdsmi)$")),
    measure_power_secs=(int, Field(default=5, ge=1)),
    country_iso_code=(str, None),
)


def _staging_validate_paths(self):
    if not self.enabled:
        return self
    source = self.source.rstrip("/")
    destination = self.destination.rstrip("/")
    if not source.startswith("/") or not destination.startswith("/"):
        raise ValueError("dataset_staging source and destination must be absolute paths")
    parts = {}
    for label, value in (("source", source), ("destination", destination)):
        parts[label] = value.split("/")[1:]
        # "a/../b" and "a/./b" spell paths that a plain prefix test sees as
        # unrelated to the directory they resolve into.
        if any(part in {"", ".", ".."} for part in parts[label]):
            raise ValueError(f"dataset_staging.{label} must not contain '.', '..' or empty path components")
    source_parts, destination_parts = parts["source"], parts["destination"]
    if len(destination_parts) < 2:
        raise ValueError("dataset_staging.destination must be a dedicated directory, not a top-level path")
    shared = min(len(source_parts), len(destination_parts))
    if source_parts[:shared] == destination_parts[:shared]:
        raise ValueError("dataset_staging source and destination must not contain each other")
    return self


# Copy a container volume's host directory onto each node before launch.
#
#     Reading ImageNet from a shared filesystem held W1 to 12k images/s on one
#     MI325X node; the same run read from ``/dev/shm`` reached 24k. When enabled,
#     the volume whose host side is ``source`` is mounted from ``destination``
#     instead. A verified copy is reused by later runs until the source changes.
DatasetStagingConfig = create_model(
    "DatasetStagingConfig",
    __base__=_Forbid,
    __validators__={
        "_validate_paths": model_validator(mode="after")(_staging_validate_paths),
    },
    enabled=(bool, False),
    source=(str, ''),
    destination=(str, ''),
    parallel_copies=(int, Field(default=48, ge=1, le=256)),
    timeout_s=(int, Field(default=3600, gt=0)),
    # A copy in /dev/shm holds node RAM until it is removed; keeping it lets
    # the next run skip the copy.
    remove_after_run=(bool, False),
)


_INPUT_NORMALIZATION = (str, Field(default="imagenet", pattern=r"^(imagenet|half)$"))
_POSITIVE_INT = (StrictInt, Field(gt=0))

# ``task_options`` holds the knobs one harness and task read in the container. Each
# model lists exactly those keys, so a misspelled key or value fails at load, and the
# validated dict, with every default filled in, is what the container receives.
NativeTaskOptions = create_model(
    "NativeTaskOptions",
    __base__=_Forbid,
    # A Vision Mamba checkpoint under the model cache, loaded when the sweep sets pretrained.
    pretrained_file=(str, None),
    # "half" scales pixels to [-1, 1] (mean and std 0.5), as HF ViT checkpoints expect.
    input_normalization=_INPUT_NORMALIZATION,
)
HfTrainerTaskOptions = create_model(
    "HfTrainerTaskOptions",
    __base__=_Forbid,
    input_normalization=_INPUT_NORMALIZATION,
)
_TASK_HARNESS_OPTIONS = {
    "strategy": (str, Field(default="ddp", pattern=r"^(ddp|fsdp)$")),
    "find_unused_parameters": (StrictBool, False),
    "activation_checkpointing": (StrictBool, False),
    "loader_workers": (StrictInt, Field(default=8, gt=0)),
    "reduce_every_microbatch": (StrictBool, False),
    "max_grad_norm": (float, Field(default=1.0, gt=0)),
}
DetectionTaskOptions = create_model(
    "DetectionTaskOptions",
    __base__=_Forbid,
    **_TASK_HARNESS_OPTIONS,
    # Pads image sides up to a multiple of this, so batches reuse a few shapes.
    pad_multiple=(StrictInt, Field(default=1, gt=0)),
    eval_batch_size=(StrictInt, Field(default=4, gt=0)),
)
SegmentationTaskOptions = create_model("SegmentationTaskOptions", __base__=_Forbid, **_TASK_HARNESS_OPTIONS)
VlmTaskOptions = create_model(
    "VlmTaskOptions",
    __base__=_Forbid,
    **_TASK_HARNESS_OPTIONS,
    eval_batch_size=(StrictInt, Field(default=4, gt=0)),
    # The image-processor pixel budget per image; 28x28 is one Qwen2.5-VL patch.
    min_pixels=(StrictInt, Field(default=128 * 28 * 28, gt=0)),
    max_pixels=(StrictInt, Field(default=512 * 28 * 28, gt=0)),
    max_new_tokens=(StrictInt, Field(default=16, gt=0)),
    eval_loss_samples=(StrictInt, Field(default=256, gt=0)),
)
_TASK_OPTIONS_MODELS = {
    ("native", "classification"): NativeTaskOptions,
    ("hf_trainer", "classification"): HfTrainerTaskOptions,
    ("task", "detection"): DetectionTaskOptions,
    ("task", "segmentation"): SegmentationTaskOptions,
    ("task", "vlm_sft"): VlmTaskOptions,
}
# Tasks whose model declares the transformer layers FSDP wraps one by one.
_FSDP_TASKS = {"vlm_sft"}

# Training settings a harness does not read. A non-default value would be silently
# ignored, so the loader rejects it and names the field.
_IGNORED_BY_HARNESS = {
    "native": ("fsdp_strategy",),
    "task": (
        "momentum",
        "lr_schedule",
        "channels_last",
        "eval_every_epochs",
        "eval_steps",
        "label_smoothing",
        "zero_init_residual",
        "max_epochs",
        "convergence",
    ),
    "hf_trainer": (
        "momentum",
        "lr_schedule",
        "channels_last",
        "eval_every_epochs",
        "eval_steps",
        "label_smoothing",
        "zero_init_residual",
        "max_epochs",
        "max_duration_seconds",
        "convergence",
    ),
}


def expected_backend(harness, sweep):
    """The model backend a sweep runs on; any other configured value is an error."""
    if harness != "native":
        return "transformers"
    if sweep.model.startswith("vim_"):
        return "mamba"
    return "transformers" if sweep.model_id else "torchvision"


def _sweep_validate_data(self):
    if self.data_mode in {"rocal", "dataset"} and not self.dataset_path:
        raise ValueError(f"{self.data_mode} sweeps require dataset_path")
    return self


VisionSweep = create_model(
    "VisionSweep",
    __base__=_Forbid,
    __validators__={
        "_validate_data": model_validator(mode="after")(_sweep_validate_data),
    },
    # Hugging Face model id: the model the task and hf_trainer harnesses load, and a
    # transformers backbone on the native harness.
    model_id=(str, ''),
    # Load pretrained weights, or train the same architecture from scratch.
    pretrained=(StrictBool, False),
    name=(str, ...),
    # The label is a path component (results, checkpoints) and a poller identifier: one
    # safe component, no separators, no dot components, no control characters.
    label=(str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")),
    model=(str, ...),
    # torchvision models, HF backbones (transformers), or Vision Mamba (mamba).
    backend=(str, Field(default='torchvision', pattern=r"^(torchvision|transformers|mamba)$")),
    precision=(str, Field(default='BF16', pattern=r"^(BF16|FP16|FP32)$")),
    batch_size=(int, Field(gt=0)),
    image_size=(int, Field(default=224, gt=0)),
    gradient_accumulation_steps=(int, Field(default=1, ge=1)),
    training_flops_per_image=(float, Field(gt=0)),
    # "dataset" is read through a torch DataLoader rather than rocAL: COCO, ADE20K
    # and ChartQA by the task harness, an ImageFolder by the hf_trainer harness.
    data_mode=(str, Field(default='synthetic', pattern=r"^(synthetic|rocal|dataset)$")),
    dataset_path=(str, ''),
    rocal_device=(str, Field(default='gpu', pattern=r"^(cpu|gpu)$")),
    augmentation=(str, Field(default='standard', pattern=r"^(standard|heavy)$")),
    rocal_num_threads=(int, Field(default=8, ge=1)),
    loader_warmup_steps=(int, Field(default=5, ge=1)),
    loader_benchmark_steps=(int, Field(default=20, ge=1)),
    # The 1-node run of this same cell. A distributed sweep must not borrow the
    # workload-level baseline, because a different cell has a different
    # throughput.
    scaling_baseline=(ScalingBaselineConfig, None),
)


def validate_sweep_selector(sweep_names, enabled_names, sweep_labels=None):
    """Reject duplicate sweeps/labels and enabled selectors with no declared run."""
    counts = Counter(sweep_names)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate training.sweeps names: {duplicates}")

    known = set(counts)
    unknown = sorted(ref for ref in enabled_names if ref not in known)
    if unknown:
        raise ValueError(f"training.enabled_sweep_list references unknown sweeps: {unknown} (known: {sorted(known)})")

    if sweep_labels is not None:
        label_counts = Counter(sweep_labels)
        duplicate_labels = sorted(key for key, count in label_counts.items() if count > 1)
        if duplicate_labels:
            raise ValueError(f"duplicate training.sweeps labels: {duplicate_labels}")
        collisions = sorted(known & set(sweep_labels))
        if collisions:
            raise ValueError(f"training sweep names and labels must be distinct: {collisions}")


class _VisionTrainingConfigMethods(_Forbid):
    def enabled_sweeps(self):
        by_name = {sweep.name: sweep for sweep in self.sweeps}
        names = self.enabled_sweep_list or list(by_name)
        return [by_name[name] for name in names]


def _training_validate_sweeps(self):
    if not self.sweeps:
        raise ValueError("training.sweeps must contain at least one workload")
    enabled = self.enabled_sweep_list or [sweep.name for sweep in self.sweeps]
    validate_sweep_selector(
        [sweep.name for sweep in self.sweeps],
        enabled,
        [sweep.label for sweep in self.sweeps],
    )
    by_name = {sweep.name: sweep for sweep in self.sweeps}
    selected = [by_name[name] for name in enabled]
    # Only perf runs measure GA overhead; other modes use GA to hold the
    # global batch fixed across node counts.
    for sweep in selected:
        if sweep.gradient_accumulation_steps == 1 or self.run_mode != "perf":
            continue
        effective_batch = sweep.batch_size * sweep.gradient_accumulation_steps * self.gpus_per_node
        baselines = [
            candidate
            for candidate in selected
            if candidate.gradient_accumulation_steps == 1
            and candidate.model == sweep.model
            and candidate.model_id == sweep.model_id
            and candidate.pretrained == sweep.pretrained
            and candidate.backend == sweep.backend
            and candidate.precision == sweep.precision
            and candidate.image_size == sweep.image_size
            and candidate.batch_size * self.gpus_per_node == effective_batch
            and candidate.data_mode == sweep.data_mode
            and candidate.rocal_device == sweep.rocal_device
            and candidate.augmentation == sweep.augmentation
        ]
        if len(baselines) != 1:
            raise ValueError(
                f"enabled GA={sweep.gradient_accumulation_steps} sweep {sweep.name!r} requires exactly one "
                "enabled GA=1 sweep with the same model, precision, resolution, and effective global batch"
            )
    if self.zero_init_residual:
        for sweep in selected:
            if sweep.model_id or not sweep.model.startswith("resnet"):
                raise ValueError(
                    f"training.zero_init_residual applies to torchvision ResNets on the native harness; "
                    f"sweep {sweep.name!r} uses model {sweep.model!r}"
                )
    for name, pattern in self.error_patterns.items():
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"training.error_patterns[{name!r}] is invalid: {exc}") from exc
    if len(set(self.milestone_steps)) != len(self.milestone_steps):
        raise ValueError("training.milestone_steps must not contain duplicates")
    if any(b <= a for a, b in zip(self.milestone_steps, self.milestone_steps[1:])):
        raise ValueError("training.milestone_steps must be strictly increasing")
    if self.lr_schedule.warmup_epochs or self.lr_schedule.milestones_epochs:
        if self.max_epochs is None:
            raise ValueError("epoch-based lr_schedule requires training.max_epochs")
        if self.lr_schedule.warmup_epochs >= self.max_epochs:
            raise ValueError("lr_schedule.warmup_epochs must be less than training.max_epochs")
        if self.lr_schedule.milestones_epochs[-1] >= self.max_epochs:
            raise ValueError("lr_schedule milestones must be less than training.max_epochs")
        if (
            self.lr_schedule.milestones_epochs
            and self.lr_schedule.warmup_epochs >= self.lr_schedule.milestones_epochs[0]
        ):
            raise ValueError("lr_schedule warmup must finish before the first milestone")
    if self.run_mode == "train_to_accuracy" and self.max_epochs is None:
        raise ValueError("train_to_accuracy requires training.max_epochs as a safety cap")
    if self.run_mode == "train_to_accuracy" and (
        self.accuracy.target_top1_pct is None or self.accuracy.target_top5_pct is None
    ):
        raise ValueError("train_to_accuracy requires explicit Top-1 and Top-5 accuracy targets")
    if self.run_mode == "train_to_accuracy" and self.convergence.target_top1_pct != self.accuracy.target_top1_pct:
        raise ValueError("train_to_accuracy convergence Top-1 target must match the final Top-1 target")
    if self.run_mode == "train_to_accuracy" and not self.convergence.stop_when_reached:
        raise ValueError("train_to_accuracy requires convergence.stop_when_reached=true")
    if self.sweep_repeats < 1:
        raise ValueError(f"sweep_repeats must be >= 1, got {self.sweep_repeats}")
    if self.trainer == "image" and not self.image_script.startswith("/"):
        raise ValueError("trainer=image requires image_script to be an absolute path inside the container")
    if self.trainer == "staged" and self.image_script:
        raise ValueError("image_script is only used when trainer=image")
    _validate_harness(self)
    if self.run_mode == "train_5k" and self.steps < 5000:
        raise ValueError("train_5k requires training.steps>=5000")
    if self.run_mode == "train_5k":
        # The benchmark records only the milestones asked for, and the metric
        # contract needs loss at each of these, so a shorter list would fail the
        # run on a missing metric after the expensive part is over.
        absent = [step for step in TRAIN_5K_LOSS_STEPS if step not in self.milestone_steps]
        if absent:
            raise ValueError(
                f"train_5k requires training.milestone_steps to include {list(TRAIN_5K_LOSS_STEPS)}; missing {absent}"
            )
    expected_phase = {
        "smoke": "smoke",
        "perf": "performance",
        "train_5k": "accuracy",
        "finetune": "accuracy",
        "train_to_accuracy": "accuracy",
    }[self.run_mode]
    if self.phase != expected_phase:
        raise ValueError(f"{self.run_mode} requires training.phase={expected_phase!r}")
    if self.phase == "accuracy" and self.warmup_steps:
        raise ValueError(
            "accuracy profiles require training.warmup_steps=0 so uncounted optimizer updates "
            "cannot alter the training recipe"
        )
    if self.enabled and self.run_mode in LONG_RUN_MODES and not self.allow_long_run:
        raise ValueError(
            f"{self.run_mode} is a protected long run; set training.enabled=true and "
            "training.allow_long_run=true explicitly"
        )
    # Synthetic batches have no validation split to evaluate against.
    real_data = any(sweep.data_mode != "synthetic" for sweep in self.enabled_sweeps())
    if self.run_mode != "perf" and real_data and not self.eval_enabled:
        raise ValueError(f"{self.run_mode} requires training.eval_enabled=true")
    # Epoch accounting comes from the rocAL loader of the native harness; reject here,
    # before any GPU is allocated.
    if self.max_epochs is not None:
        for sweep in self.sweeps:
            if self.harness != "native" or sweep.data_mode != "rocal":
                raise ValueError(
                    f"training.max_epochs needs the native harness with rocAL data; sweep {sweep.label!r} "
                    f"runs harness {self.harness!r} with data_mode {sweep.data_mode!r}"
                )
    if self.host_libibverbs is not None:
        if not self.distributed:
            raise ValueError("training.host_libibverbs applies to distributed runs only")
        if not self.host_libibverbs.startswith("/"):
            raise ValueError("training.host_libibverbs must be an absolute path inside the container")
    return self


def _validate_harness(self):
    """Reject combinations the selected harness cannot honour, naming each field."""
    if (self.harness == "task") != (self.task != "classification"):
        raise ValueError("training.task other than classification requires harness=task, and only then")
    options_model = _TASK_OPTIONS_MODELS[(self.harness, self.task)]
    try:
        self.task_options = options_model.model_validate(self.task_options).model_dump()
    except ValidationError as exc:
        problems = "; ".join(
            f"task_options.{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
        )
        raise ValueError(f"harness {self.harness!r} task {self.task!r}: {problems}") from None
    options = self.task_options
    if self.harness == "task":
        if options["strategy"] == "fsdp" and self.task not in _FSDP_TASKS:
            raise ValueError(f"task_options.strategy 'fsdp' is supported for {sorted(_FSDP_TASKS)}, not {self.task!r}")
        if options["activation_checkpointing"] and options["strategy"] != "fsdp":
            raise ValueError("task_options.activation_checkpointing requires strategy 'fsdp'")
    if self.task == "vlm_sft" and options["min_pixels"] > options["max_pixels"]:
        raise ValueError("task_options.min_pixels must not exceed max_pixels")
    fields = type(self).model_fields
    ignored = [
        name
        for name in _IGNORED_BY_HARNESS[self.harness]
        if getattr(self, name) != fields[name].get_default(call_default_factory=True)
    ]
    if ignored:
        raise ValueError(f"harness {self.harness!r} does not read {ignored}; remove them or use their defaults")
    if self.harness != "native":
        if self.optimizer != "adamw":
            raise ValueError(f"harness {self.harness!r} trains with AdamW; set training.optimizer to 'adamw'")
        if self.trainer == "image":
            raise ValueError(f"trainer=image runs one script; harness {self.harness!r} needs the staged task modules")
    for sweep in self.sweeps:
        backend = expected_backend(self.harness, sweep)
        if sweep.backend != backend:
            raise ValueError(f"sweep {sweep.name!r} on harness {self.harness} requires backend {backend!r}")
        if self.harness != "native":
            if not sweep.model_id:
                raise ValueError(f"{self.harness} harness requires sweep.model_id; sweep {sweep.name!r} has none")
            if sweep.precision != "BF16":
                raise ValueError(
                    f"harness {self.harness!r} trains in BF16; sweep {sweep.name!r} sets {sweep.precision}"
                )
            if sweep.data_mode != "dataset":
                raise ValueError(
                    f"harness {self.harness!r} reads data_mode 'dataset'; sweep {sweep.name!r} sets {sweep.data_mode!r}"
                )
        elif sweep.data_mode == "dataset":
            raise ValueError(f"sweep {sweep.name!r}: data_mode 'dataset' is read by the task and hf_trainer harnesses")
        if self.harness == "native" and sweep.pretrained:
            if backend == "torchvision":
                raise ValueError(f"sweep {sweep.name!r}: pretrained weights are not loaded for torchvision models")
            if backend == "mamba" and not options["pretrained_file"]:
                raise ValueError(
                    f"sweep {sweep.name!r}: a pretrained Vision Mamba sweep needs task_options.pretrained_file"
                )
        if self.trainer == "image" and backend == "mamba":
            raise ValueError(
                f"trainer=image runs one script; sweep {sweep.name!r} needs the staged Vision Mamba module"
            )


def _training_require_dmesg(cls, value):
    if value is not True:
        raise ValueError("training.verify_dmesg must be true: the suite always scans the host kernel log")
    return value


def _training_require_checkpoint(cls, value):
    if value is not True:
        raise ValueError("training.checkpoint_enabled must be true: the suite always validates save/load")
    return value


VisionTrainingConfig = create_model(
    "VisionTrainingConfig",
    __base__=_VisionTrainingConfigMethods,
    __validators__={
        "_validate_sweeps": model_validator(mode="after")(_training_validate_sweeps),
        "_require_checkpoint": field_validator("checkpoint_enabled")(classmethod(_training_require_checkpoint)),
        "_require_dmesg": field_validator("verify_dmesg")(classmethod(_training_require_dmesg)),
    },
    # Scorecard workload id (W1 = ResNet-50, W3 = ViT-B/16, ...). Recorded in
    # the result artifact and cross-checked on parse so a result cannot be
    # attributed to the wrong workload row.
    workload=(str, Field(default='W1', pattern='^W\\d+$')),
    distributed=(bool, False),
    master_port=(int, Field(default=29500, gt=1024, lt=65536)),
    enabled=(bool, True),
    allow_long_run=(bool, False),
    phase=(str, Field(default='performance', pattern=r"^(smoke|performance|accuracy)$")),
    # finetune is a run of arbitrary length, usually from pretrained weights: the
    # accuracy phase (eval, loss curve, convergence) without train_5k's 5000-step
    # floor. No shipped config uses it yet.
    run_mode=(str, Field(default='perf', pattern=rf"^({'|'.join(RUN_MODES)})$")),
    gpus_per_node=(int, Field(default=8, gt=0)),
    warmup_steps=(int, Field(default=10, ge=0)),
    steps=(int, Field(default=50, ge=1)),
    max_epochs=(int, Field(default=None, ge=1)),
    max_duration_seconds=(int, Field(default=None, ge=1)),
    eval_enabled=(bool, False),
    eval_every_epochs=(int, Field(default=1, ge=1)),
    eval_steps=(int, Field(default=None, ge=1)),
    eval_sample_count=(int, Field(default=50000, ge=1)),
    milestone_steps=(list[int], Field(default_factory=lambda: [100, 500, 1000, 5000])),
    num_classes=(int, Field(default=1000, gt=1)),
    channels_last=(bool, True),
    # Starts each residual block's last BatchNorm scale at zero, so every
    # block begins as the identity (Goyal et al., 2017). Torchvision ResNets only.
    zero_init_residual=(bool, False),
    # Training loss only; the reported validation loss stays plain cross-entropy.
    label_smoothing=(float, Field(default=0.0, ge=0, lt=1)),
    learning_rate=(float, Field(default=0.1, gt=0)),
    optimizer=(str, Field(default='sgd', pattern=r"^(sgd|adamw)$")),
    # "native" drives our own DDP loop; "hf_trainer" hands the loop to
    # Hugging Face Trainer with FSDP and reconstructs the same metric contract
    # from callbacks; "task" runs a detection, segmentation or multimodal SFT
    # loop. Both need an image carrying transformers.
    harness=(str, Field(default='native', pattern=rf"^({'|'.join(HARNESSES)})$")),
    # staged copies this repo's benchmark into the container. image runs a
    # script the container already has, at image_script, and does not copy ours.
    # That script has to accept this suite's arguments and print the same
    # result marker. An image that ships torch and torchvision but no trainer
    # stays on staged.
    trainer=(str, Field(default='staged', pattern=r"^(staged|image)$")),
    image_script=(str, ''),
    task=(str, Field(default='classification', pattern=rf"^({'|'.join(TASKS)})$")),
    # Checked against the harness and task's own options model; see _TASK_OPTIONS_MODELS.
    task_options=(dict, Field(default_factory=dict)),
    # Where checkpoints are written. Defaults to the run's log dir; large
    # models need a filesystem with room for a full sharded checkpoint.
    checkpoint_dir=(str, None),
    # The task and hf_trainer harnesses' FSDP sharding. full_shard spreads
    # parameters over every rank; hybrid_shard shards within a node and
    # replicates across nodes, which suits models small enough that cross-node
    # all-gather dominates.
    fsdp_strategy=(str, Field(default='full_shard', pattern=r"^(full_shard|hybrid_shard)$")),
    # The host's libibverbs, bind-mounted at this container path, replaces the
    # image's copy before the RDMA check. For fabrics whose kernel driver needs a
    # newer libibverbs than the image ships; unset uses the image's library.
    host_libibverbs=(str, None),
    # Sweeps read the same shards back to back, so a sweep's position decides
    # how warm the page cache is when it runs. Repeating every sweep in a
    # reshuffled order and reporting medians keeps that out of the comparison.
    # 1 keeps the single-pass behaviour.
    sweep_repeats=(int, 1),
    sweep_order_seed=(int, 2026),
    momentum=(float, Field(default=0.9, ge=0)),
    weight_decay=(float, Field(default=0.0001, ge=0)),
    lr_schedule=(LearningRateScheduleConfig, Field(default_factory=LearningRateScheduleConfig)),
    timeout_s=(int, Field(default=1800, gt=0)),
    # NCCL startup (init plus one all-reduce) must finish within
    # startup_timeout_s. A start that no rank finishes is relaunched up to
    # startup_retries times; the failed attempt's logs are kept and the
    # relaunches are recorded in the report.
    startup_timeout_s=(int, Field(default=300, gt=0)),
    startup_retries=(int, Field(default=0, ge=0, le=5)),
    # Per-rank setup (loader file scans, dataset builds, rank 0's weight read)
    # is awaited through the rendezvous store for up to setup_timeout_s, so a
    # node with a cold filesystem cache does not trip the collective timeout.
    setup_timeout_s=(int, Field(default=1800, gt=0)),
    omp_num_threads=(int, Field(default=1, gt=0)),
    verify_dmesg=(bool, True),
    peak_tflops_per_gpu=(float, Field(gt=0)),
    checkpoint_enabled=(bool, True),
    checkpoint_keep_file=(bool, False),
    loss_curve=(LossCurveConfig, Field(default_factory=LossCurveConfig)),
    accuracy=(AccuracyConfig, Field(default_factory=AccuracyConfig)),
    scaling_baseline=(ScalingBaselineConfig, Field(default_factory=ScalingBaselineConfig)),
    convergence=(ConvergenceConfig, Field(default_factory=ConvergenceConfig)),
    codecarbon=(CodeCarbonConfig, Field(default_factory=CodeCarbonConfig)),
    dataset_staging=(DatasetStagingConfig, Field(default_factory=DatasetStagingConfig)),
    env_vars=(dict[str, str], Field(default_factory=dict)),
    error_patterns=(dict[str, str], Field(default_factory=dict)),
    sweeps=(list[VisionSweep], ...),
    enabled_sweep_list=(list[str], Field(default_factory=list)),
)


class _VisionVariantConfigMethods(BaseVariantConfig):
    @property
    def gpu_arch(self):
        """Alias kept for the shared report and orchestration layers."""
        return self.gpu_name

    def sweep(self, sweep_ref):
        for sweep in self.training.sweeps:
            if sweep_ref in (sweep.name, sweep.label):
                return sweep
        raise KeyError(f"unknown PyTorch Vision sweep: {sweep_ref}")

    def scaling_baseline_for(self, sweep_ref):
        sweep = self.sweep(sweep_ref)
        if sweep.scaling_baseline is not None:
            return sweep.scaling_baseline
        return self.training.scaling_baseline

    def cell_key(self, sweep_ref, image_size=None, batch_size=None):
        sweep = self.sweep(sweep_ref)
        if image_size is not None and str(image_size) != str(sweep.image_size):
            raise ValueError(f"report image size {image_size} does not match {sweep.label}: {sweep.image_size}")
        if batch_size is not None and int(batch_size) != sweep.batch_size:
            raise ValueError(f"report batch size {batch_size} does not match {sweep.label}: {sweep.batch_size}")
        return sweep.name

    def expected_cells(self):
        return [sweep.name for sweep in self.training.sweeps]


def _variant_uppercase_gpu_name(cls, value):
    name = value.strip().upper()
    if name not in _ALLOWED_GPU_NAMES:
        raise ValueError(f"gpu_name must be one of {list(_ALLOWED_GPU_NAMES)}, got {value!r}")
    return name


def _variant_validate_dataset_staging(self):
    staging = self.training.dataset_staging
    if not staging.enabled:
        return self
    # The staged copy replaces a volume in the container spec the suite launches. A
    # persistent or no_launch container is attached as it stands, with whatever it
    # already mounts, and a newly launched persistent one outlives a copy that is
    # removed after the run; either way the suite could report one dataset and train
    # on another.
    if self.container.lifetime != "per_run":
        raise ValueError(
            f"training.dataset_staging requires container.lifetime='per_run', got {self.container.lifetime!r}: "
            "the staged copy can only be mounted into a container this run launches"
        )
    volumes = self.container.runtime.args.get("volumes") or []
    hosts = [str(volume).split(":", 1)[0].rstrip("/") for volume in volumes]
    if staging.source.rstrip("/") not in hosts:
        raise ValueError(
            f"dataset_staging.source {staging.source!r} must be the host side of a container volume; "
            f"volumes are {volumes}"
        )
    return self


def _variant_validate_host_libibverbs(self):
    # The copy rewrites the image's library in the container; only a container this
    # run launches, and then deletes, may be changed that way.
    if self.training.host_libibverbs is not None and self.container.lifetime != "per_run":
        raise ValueError(
            f"training.host_libibverbs requires container.lifetime='per_run', got {self.container.lifetime!r}"
        )
    return self


def _variant_validate_threshold_coverage(self):
    spec_problems = []
    for cell, specs in sorted(self.thresholds.items()):
        if not isinstance(specs, dict):
            spec_problems.append(f"{cell}: must map metric names to threshold specs")
            continue
        for metric, spec in sorted(specs.items()):
            if not metric.startswith(METRIC_PREFIX) or metric[len(METRIC_PREFIX) :] not in METRIC_UNITS:
                spec_problems.append(f"{cell}: unknown metric {metric!r}")
                continue
            problem = _spec_problem(spec)
            if problem:
                spec_problems.append(f"{cell} {metric}: {problem}")
    # Always an error: these are typos, and a gate that silently vanishes defeats the suite.
    if spec_problems:
        raise ValueError("invalid threshold specs: " + "; ".join(spec_problems))

    expected = set(self.expected_cells())
    present = set(self.thresholds)
    problems = []

    missing_cells = sorted(expected - present)
    extra_cells = sorted(present - expected)
    if missing_cells:
        problems.append(f"sweep cells with no threshold entry: {missing_cells}")
    if extra_cells:
        problems.append(f"threshold keys matching no sweep cell: {extra_cells}")

    training = self.training
    unproducible = unproducible_metrics(training.harness, training.task)
    for cell, specs in sorted(self.thresholds.items()):
        named = sorted(metric for metric in specs if metric[len(METRIC_PREFIX) :] in unproducible)
        if named:
            spec_problems.append(f"{cell}: harness {training.harness!r} task {training.task!r} never reports {named}")
    for sweep in training.sweeps:
        baseline = sweep.scaling_baseline or training.scaling_baseline
        if baseline.accuracy_metric in unproducible:
            spec_problems.append(
                f"{sweep.name}: scaling_baseline.accuracy_metric {baseline.accuracy_metric!r} is not reported "
                f"by task {training.task!r}"
            )
    if spec_problems:
        raise ValueError("invalid threshold specs: " + "; ".join(spec_problems))

    missing_metrics = {}
    required_names = set(GATED_METRICS) - unproducible
    if self.training.run_mode == "train_to_accuracy":
        required_names.update(
            {
                "top1_accuracy_pct",
                "top5_accuracy_pct",
                "eval_completed",
                "eval_sample_count",
                "loss_decreased",
                "steps_to_target",
                "time_to_target_seconds",
                "learning_rate_initial",
                "learning_rate_final",
                "data_loader_images_per_sec",
                "codecarbon_tracking_active",
            }
        )
    required = [f"training.{name}" for name in sorted(required_names)]
    for cell in sorted(expected & present):
        absent = [name for name in required if name not in (self.thresholds.get(cell) or {})]
        if absent:
            missing_metrics[cell] = absent
    if missing_metrics:
        problems.append(f"cells missing gated-metric specs: {missing_metrics}")
    if self.training.run_mode == "train_to_accuracy":
        expected_accuracy = {
            "training.top1_accuracy_pct": self.training.accuracy.target_top1_pct,
            "training.top5_accuracy_pct": self.training.accuracy.target_top5_pct,
        }
        for cell in sorted(expected & present):
            cell_thresholds = self.thresholds.get(cell) or {}
            for metric, target in expected_accuracy.items():
                spec = cell_thresholds.get(metric) or {}
                if spec.get("kind") != "min" or spec.get("value") != target:
                    problems.append(f"{cell} {metric} must be a min gate matching configured target {target}")

    if problems:
        message = "threshold.json does not match the PyTorch Vision sweep; " + "; ".join(problems)
        if self.enforce_thresholds:
            raise ValueError(message)
        warnings.warn(f"{message} (enforce_thresholds=false -> record-only)", stacklevel=3)
    return self


VisionVariantConfig = create_model(
    "VisionVariantConfig",
    __base__=_VisionVariantConfigMethods,
    __validators__={
        "_uppercase_gpu_name": field_validator('gpu_name')(classmethod(_variant_uppercase_gpu_name)),
        "_validate_dataset_staging": model_validator(mode="after")(_variant_validate_dataset_staging),
        "_validate_host_libibverbs": model_validator(mode="after")(_variant_validate_host_libibverbs),
        "_validate_threshold_coverage": model_validator(mode="after")(_variant_validate_threshold_coverage),
    },
    framework=(str, Field(pattern=r"^(pytorch_vision_training)$")),
    gpu_name=(str, ...),
    training=(VisionTrainingConfig, ...),
)


def _check_no_changeme(raw):
    found = find_placeholders(raw, format_key=_printable_key)
    if found:
        raise ValueError(f"replace <changeme> with the value for your setup in {', '.join(found)}")


def resolve_node_thresholds(thresholds, num_nodes):
    """Select each spec's ``by_nodes`` entry for this cluster's node count.

    Throughput falls as nodes are added, so one cell can carry a bound per
    topology: ``{"kind": "min", "by_nodes": {"2": {"value": 4000}}}``. The
    entry for ``num_nodes`` is merged over the spec's other fields. A node
    count with no entry keeps the spec's own ``value`` if it has one and is
    otherwise record-only, so an uncalibrated topology never gates on another
    topology's numbers.
    """
    resolved = {}
    for cell, specs in thresholds.items():
        if not isinstance(specs, dict):
            resolved[cell] = specs
            continue
        resolved[cell] = {}
        for metric, spec in specs.items():
            if not isinstance(spec, dict) or "by_nodes" not in spec:
                resolved[cell][metric] = spec
                continue
            by_nodes = spec["by_nodes"]
            # Lookup below uses str(num_nodes), so "02" would validate yet never match.
            if not isinstance(by_nodes, dict) or not all(
                isinstance(key, str) and re.fullmatch(r"[1-9][0-9]*", key) and isinstance(entry, dict)
                for key, entry in by_nodes.items()
            ):
                raise ValueError(
                    f"{cell} {metric}: by_nodes must map canonical node counts (1, 2, 16; no leading zeros) "
                    "to threshold specs"
                )
            for key, entry in by_nodes.items():
                problem = _spec_field_problem(entry)
                if problem:
                    raise ValueError(f"{cell} {metric}: by_nodes[{key}] {problem}")
            merged = {key: value for key, value in spec.items() if key != "by_nodes"}
            # The spec's own fields are checked on every topology, before the record-only
            # fallback below can replace them: a misspelled default ("vaule") must fail
            # here, not turn the gate off on a node count with no by_nodes entry.
            problem = _spec_field_problem(merged)
            if problem:
                raise ValueError(f"{cell} {metric}: {problem}")
            if str(num_nodes) in by_nodes:
                # A listed topology must be complete: a typo in its bound has to fail
                # validation, not quietly turn the gate off.
                merged.update(by_nodes[str(num_nodes)])
            elif "value" not in merged and merged.get("kind") != "info":
                merged = {"kind": "info"}
            resolved[cell][metric] = merged
    return resolved


_SPEC_KINDS = ("info", "min", "max", "max_ms", "min_tok_s", "within", "min_ratio")
_SPEC_FIELDS = ("kind", "value", "tolerance_pct", "reference")
_SPEC_REQUIRES = {
    "min": ("value",),
    "max": ("value",),
    "max_ms": ("value",),
    "min_tok_s": ("value",),
    "within": ("value", "tolerance_pct"),
    "min_ratio": ("value", "reference"),
}


_FINITE_NUMBER = TypeAdapter(FiniteNumber)


def _is_number(value):
    try:
        _FINITE_NUMBER.validate_python(value)
    except ValidationError:
        return False
    return True


def _spec_field_problem(spec):
    """Problem with the fields a spec (or a by_nodes entry) sets, or None."""
    if not isinstance(spec, dict):
        return "must be an object"
    unknown = sorted(set(spec) - set(_SPEC_FIELDS))
    if unknown:
        return f"has unknown field(s) {unknown}; expected some of {list(_SPEC_FIELDS)}"
    for field in ("value", "tolerance_pct"):
        if field in spec and not _is_number(spec[field]):
            return f"{field} must be a number, got {spec[field]!r}"
    if "tolerance_pct" in spec and float(spec["tolerance_pct"]) < 0:
        return f"tolerance_pct must not be negative, got {spec['tolerance_pct']!r}"
    if "kind" in spec and spec["kind"] not in _SPEC_KINDS:
        return f"has unknown kind {spec['kind']!r}; expected one of {list(_SPEC_KINDS)}"
    if "reference" in spec:
        reference = spec["reference"]
        if not (isinstance(reference, str) and reference):
            return "reference must be a metric name"
        # Verdicts look the reference up in the artifact's training.* actuals, so a name
        # outside the registry could never be satisfied and would fail every run.
        short = reference[len(METRIC_PREFIX) :] if reference.startswith(METRIC_PREFIX) else None
        if short not in METRIC_UNITS:
            return f"reference {reference!r} is not a registered training metric (use training.<name>)"
    return None


def _spec_problem(spec):
    """Problem with a fully resolved spec, or None."""
    problem = _spec_field_problem(spec)
    if problem:
        return problem
    kind = spec.get("kind")
    if kind is None:
        return "has no kind"
    absent = [field for field in _SPEC_REQUIRES.get(kind, ()) if field not in spec]
    if absent:
        return f"kind {kind!r} needs {absent}"
    return None


def load_vision_variant(config_path, cluster_dict):
    """Load, substitute, and validate a PyTorch Vision config/threshold pair."""
    raw, thresholds = substitute_config(config_path, cluster_dict)
    _check_no_changeme(raw)
    num_nodes = len((cluster_dict or {}).get("node_dict") or {}) or 1
    raw["thresholds"] = resolve_node_thresholds(thresholds, num_nodes)
    return VisionVariantConfig(**raw)
