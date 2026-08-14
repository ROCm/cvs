"""Config schema for the RCCL suites (rccl_perf, rccl_regression, rccl_pairwise).

Defaults mirror the ``.get(key, default)`` call sites in ``cvs/lib/rccl_lib.py``
and ``cvs/tests/rccl/``, which are what actually takes effect when a key is
absent. Several differ from the values in the shipped sample config.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class RcclMpiParams(BaseModel):
    """MPI launch settings for the mpirun that drives rccl-tests."""

    model_config = ConfigDict(extra="allow")

    no_of_nodes: str = Field(
        default="2",
        description="Number of cluster nodes to launch MPI ranks on. Multiplied by no_of_local_ranks to size the job.",
    )
    no_of_local_ranks: str = Field(
        default="8",
        description="MPI ranks per node, normally one per GPU.",
    )
    mpi_pml: str = Field(
        default="auto",
        description=(
            "MPI Point-to-Point Messaging Layer: 'auto' (auto-detect UCX support), 'ucx' (force UCX), "
            "or 'ob1' (force OpenIB/TCP fallback). This is an MPI launch option rather than an env-script setting, "
            "which is why it lives in the config rather than the environment script."
        ),
        examples=["auto", "ucx", "ob1"],
    )
    mpi_dir: str = Field(
        default="/usr/local/bin",
        description=(
            "Open MPI install prefix on every node; a trailing /bin is stripped. Used for mpirun and, on "
            "Spur/Slurm, OPAL_PREFIX plus OMPI_MCA_* exports, so do not put those in the env script."
        ),
        examples=["/home/{user-id}/openmpi/bin"],
    )
    mpi_oob_port: str = Field(
        default="eth0",
        description=(
            "TCP interface for MPI out-of-band communication. Bare metal: mpirun --mca btl/oob_tcp_if_include. "
            "Managed compute: OMPI_MCA_btl_tcp_if_include and oob_tcp_if_include, generated in rccl_lib."
        ),
    )
    net_dev_list: str = Field(
        default="",
        description=(
            "Optional UCX network device list, consulted only when the PML resolves to UCX. "
            "Absent from the sample config; leave empty to let UCX choose."
        ),
        examples=["mlx5_0:1"],
    )
    ucx_tls: str = Field(
        default="tcp",
        description=(
            "Optional UCX transport list, consulted only when the PML resolves to UCX. Absent from the sample config."
        ),
        examples=["tcp", "rc,sm"],
    )


class RcclTestParams(BaseModel):
    """Arguments passed through to the rccl-tests binaries."""

    model_config = ConfigDict(extra="allow")

    rccl_collective: List[str] = Field(
        default_factory=list,
        description=(
            "rccl-tests binary names in rccl_tests_dir, one test per collective. Thresholds (results), report "
            "series and sub-test labels are keyed by these names. all_reduce_bias_perf is optional and needs an "
            "RCCL build exporting ncclAllReduceWithBias; its JSON rows report the collective as AllReduce."
        ),
        examples=[["all_reduce_perf", "all_gather_perf"]],
    )
    rccl_tests_dir: str = Field(
        default="/usr/local/rccl-tests/build",
        description="Directory containing the built rccl-tests binaries on every node.",
        examples=["/home/{user-id}/rccl-tests/build"],
    )
    start_msg_size: str = Field(
        default="1024",
        description="Smallest message size to sweep, passed as -b.",
    )
    end_msg_size: str = Field(
        default="16g",
        description="Largest message size to sweep, passed as -e.",
    )
    step_function: str = Field(
        default="2",
        description="Multiplication factor between successive message sizes, passed as -f.",
    )
    threads_per_gpu: str = Field(
        default="1",
        description="Threads per GPU, passed as -t.",
    )
    warmup_iterations: str = Field(
        default="10",
        description="Warm-up iterations run before timing begins, passed as -w.",
    )
    no_of_iterations: str = Field(
        default="20",
        description="Timed iterations per message size, passed as -n.",
    )
    no_of_cycles: str = Field(
        default="1",
        description="Number of times the whole sweep is repeated, passed as -N.",
    )
    check_iteration_count: str = Field(
        default="1",
        description="Correctness-check iteration count, passed as -c. Set to 0 to skip result validation.",
    )
    data_types: List[str] = Field(
        default_factory=lambda: ["float"],
        description=(
            "Data types to sweep. The configured rccl_result_file name is suffixed with each type, so 'float' "
            "produces rccl_result_file_float.json on the head node."
        ),
        examples=[["float"]],
    )
    rccl_timeout: Optional[str] = Field(
        default=None,
        description="rccl-tests internal timer in seconds, passed as -T. Omit to leave the flag unset.",
        examples=["1800"],
    )
    output_algo_proto_channels: bool = Field(
        default=False,
        description="Enable rccl-tests' -A 1 algorithm/protocol/channels diagnostic output.",
    )


class RcclCvsParams(BaseModel):
    """CVS-side verification and bookkeeping, applied around the rccl-tests run."""

    model_config = ConfigDict(extra="allow")

    nic_model: str = Field(
        default="ainic",
        description="NIC family used to select model-specific validations.",
        examples=["thor", "ainic", "connectx"],
    )
    cluster_snapshot_debug: str = Field(
        default="False",
        description=(
            "Capture and diff a cluster metrics snapshot either side of each test. Matched case-insensitively "
            "against 'True', so this is a string rather than a JSON boolean."
        ),
        examples=["False", "True"],
    )
    verify_bus_bw: str = Field(
        default="True",
        description=(
            "Enforce every resolved results entry against the measured bus bandwidth. Matched "
            "case-insensitively against 'True'. Thor all_reduce float at 8589934592 bytes is guide-backed for "
            "16-128 total ranks; other NICs and unlisted rank counts fall back to flat examples, which are also "
            "enforced, so calibrate them or add NIC/rank entries. MI300X must set all_reduce entries to 304. "
            "Regression and pairwise use the same entries. Set to 'False' only for runs that are not "
            "qualification."
        ),
        examples=["True", "False"],
    )
    bus_bw_tolerance: str = Field(
        default="1.0",
        description=(
            "Fraction in (0, 1] of the reference bus bandwidth a measurement must reach; 1.0 means no slack. A "
            "value below 1.0 lets results under the published bar pass and logs a warning."
        ),
        examples=["1.0", "0.95"],
    )
    fabric: str = Field(
        default="scale_out",
        description=(
            "Which results table applies. 'scale_out' uses results.<nic> then the flat table; 'scale_up' uses "
            "only results.scale_up (see the mi300x and mi350x single-node configs). Unknown values warn and "
            "fall back to scale_out."
        ),
        examples=["scale_out", "scale_up"],
    )
    topology_check: str = Field(
        default="warn",
        description=(
            "How CVS reacts when rccl-tests' reported nodes, ranks, ranksPerNode and gpusPerRank disagree with "
            "the topology CVS launched. 'warn' logs and records the mismatch; 'strict' fails the test; 'off' "
            "disables only the requested-versus-reported comparison. Checks are skipped when all rows omit "
            "topology. Use 'strict' once your rccl-tests build reports per-node rank counts correctly."
        ),
        examples=["warn", "strict", "off"],
    )
    dmesg_during_test: str = Field(
        default="False",
        description=(
            "When 'True', scan each node's dmesg between the Starting Test and End of Test markers written "
            "around each perf or regression test, instead of the clock window from the first node. A node whose "
            "start marker is gone falls back to the clock window. Requires passwordless sudo."
        ),
        examples=["False", "True"],
    )
    report_ecc_delta: str = Field(
        default="False",
        description=(
            "When 'True', capture amd-smi ECC_BLOCKS (CE, UE and DE counters) with 'amd-smi metric -g all --json' "
            "(60 s timeout) and log a post-test INFO table. Warns, and does not fail, if a counter increases. A "
            "GPU present in only one snapshot is warned as missing data, and a node with no usable amd-smi "
            "output is reported as NO_DATA. Raw amd-smi JSON is DEBUG-only. Requires passwordless sudo, the "
            "same gate as dmesg."
        ),
        examples=["False", "True"],
    )
    report_ecc_blocks: List[str] = Field(
        default_factory=list,
        description=(
            "Optional list used when report_ecc_delta is 'True': only these ECC blocks are captured, compared "
            "and reported. Omit or leave empty for all blocks. An unknown name fails the test. Allowed: UMC, "
            "SDMA, GFX, MMHUB, PCIE_BIF, HDP, XGMI_WAFL."
        ),
        examples=[["UMC", "XGMI_WAFL"]],
    )
    verify_bw_dip: str = Field(
        default="True",
        description=(
            "Flag bandwidth dips across the message-size sweep. Runs with or without expected results, since "
            "the dip analysis is relative to the rest of the run."
        ),
        examples=["True", "False"],
    )
    verify_lat_dip: str = Field(
        default="True",
        description="Flag latency spikes across the message-size sweep, using the same relative analysis as verify_bw_dip.",
        examples=["True", "False"],
    )
    rccl_result_file: str = Field(
        default="/tmp/rccl_result_output.json",
        description="Path on the head node where rccl-tests writes its JSON results, suffixed with each entry of data_types.",
        examples=["/home/{user-id}/rccl_result_file.json"],
    )
    cvs_exec_timeout: str = Field(
        default="2400",
        description="CVS-side outer cap, in seconds, on the SSH-exec call wrapping mpirun.",
    )
    pairwise_min_bw: str = Field(
        default="0",
        description=(
            "Minimum bus bandwidth in GB/s required for rccl_pairwise Phase 2 incremental admission. Phase 1 "
            "pairwise never gates on bandwidth. Set to 0 to skip the check."
        ),
        examples=["300"],
    )
    pairwise_results_file: str = Field(
        default="/tmp/rccl_pairwise_results.json",
        description=(
            "Local JSON file where rccl_pairwise.py persists the Phase 1 pass/fail lists and the Phase 2 final "
            "valid/excluded host lists."
        ),
    )
    results: Dict[str, Dict[str, Dict[str, str]]] = Field(
        default_factory=dict,
        description=(
            "Deprecated location for the expected bus bandwidth table; move it to rccl.results. Used only when "
            "rccl.results is absent, and logs a warning."
        ),
        examples=[{"all_reduce_perf": {"bus_bw": {"8589934592": "330.00"}}}],
    )


class RcclConfigFile(BaseModel):
    """Schema for the rccl section of the RCCL test config file."""

    model_config = ConfigDict(extra="allow")

    env_source_script: str = Field(
        default="/dev/null",
        description=(
            "Shell script sourced on every node before the run, carrying RCCL/NCCL/UCX tuning environment "
            "variables. Path settings live in mpi_params and rccl_test_params instead."
        ),
        examples=["/home/{user-id}/thor2_env_script.sh"],
    )
    mpi_params: RcclMpiParams = Field(default_factory=RcclMpiParams, description="MPI launch settings.")
    rccl_test_params: RcclTestParams = Field(
        default_factory=RcclTestParams, description="Arguments passed to the rccl-tests binaries."
    )
    cvs_params: RcclCvsParams = Field(
        default_factory=RcclCvsParams, description="CVS-side verification and bookkeeping."
    )
    results: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Expected bus bandwidth, read when verify_bus_bw is 'True'. Per-NIC and scale_up tables (results.thor, "
            "results.connectx, results.scale_up) are keyed '<collective>-<dtype>-<total ranks>' then message "
            "size in bytes then metric; null means no bar is published. Flat entries keyed by collective name "
            "are the fallback. Thor scale-out all_reduce float at 8589934592 bytes is >= 350 GB/s for 16-128 "
            "total ranks (an exact key per rank count, enforced with bus_bw_tolerance 1.0); another topology "
            "with the same rank count resolves to the same entry and must override it. Set every all_reduce "
            "entry to 304 for MI300X. The shipped single-node (1 node, 8 ranks) entries are calibration values, "
            "95% of the median in-place bus bandwidth at 8589934592 bytes on one healthy node, read by "
            "rccl_perf, rccl_regression and the rccl_pairwise Phase 0 sanity run under the scale_out fabric; "
            "other NIC and platform combinations must add or override the 8-rank entry. The published "
            "single-node guide bars (350 MI350X, 304 MI300X) live under results.scale_up in the single-node "
            "guide configs. Thresholds depend on cluster size, so retune them for your topology."
        ),
        examples=[{"thor": {"all_reduce_perf-float-8": {"8589934592": {"bus_bw": "362.90"}}}}],
    )
    regression: Dict[str, List[str]] = Field(
        default_factory=dict,
        description=(
            "Regression sweep keyed by NCCL_* environment variable name, each mapping to the values to try. "
            "CVS runs the Cartesian product of all combinations. Channel counts use a 'min-max' string such as "
            "'16-16', or 'default'. The Tree algorithm is automatically filtered to run only with all_reduce_perf. "
            "Used by rccl_regression only."
        ),
        examples=[{"NCCL_ALGO": ["Ring", "Tree"], "NCCL_PROTO": ["Simple"]}],
    )
