'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Real `AtomConfig` objects for unit tests that exercise the job, without the load path.
'''

from cvs.lib.inference.atom.atom_config_loader import AtomBlock, AtomConfig
from cvs.parsers.schemas import Paths, ServingBenchmarkParams, ServingContainerSpec, ServingServerParams, Timeouts

MODEL_ID = "openai/gpt-oss-120b"
CELL = "ISL=1024,OSL=1024,TP=8,PP=1,CONC=128"


def make_variant(
    *,
    driver="atom",
    tp=8,
    pp=1,
    nnodes=1,
    master_port=29501,
    port=8000,
    model=MODEL_ID,
    max_model_length=8192,
    engine_args=None,
    client_args=None,
    env=None,
    runtime=None,
    ib_netdev="eth0",
    ib_hca_devices=None,
    scaling_baseline_output_throughput=None,
    log_dir="/LOGS",
    hf_token_file="/home/x/.hf",
    **fields,
):
    """An `AtomConfig` built from its own blocks, so a test can set a combination the load path refuses.

    The blocks validate on their own; the config's cross-field checks do not run, which
    lets a test hold a multinode shape that the loader would reject.
    """
    return AtomConfig.model_construct(
        paths=Paths(shared_fs="/shared", models_dir="/models", log_dir=log_dir, hf_token_file=hf_token_file),
        container=ServingContainerSpec(
            name="c",
            image="rocm/atom:latest",
            runtime=runtime or {"name": "docker"},
            env=dict(env or {}),
        ),
        server_params=ServingServerParams(
            model=model,
            tp=tp,
            pp=pp,
            nnodes=nnodes,
            master_port=master_port,
            port=port,
            max_model_length=max_model_length,
            engine_args=dict(engine_args or {}),
        ),
        benchmark_params=ServingBenchmarkParams(
            num_prompts=100,
            random_range_ratio=0.8,
            scaling_baseline_output_throughput=scaling_baseline_output_throughput,
            client_args=dict(client_args or {}),
        ),
        timeouts=Timeouts(),
        atom=AtomBlock(driver=driver),
        runs=[CELL],
        sweeps={CELL: {}},
        ib_hca_devices=ib_hca_devices,
        ib_netdev=ib_netdev,
        **fields,
    )
