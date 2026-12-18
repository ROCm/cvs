.. meta::
  :description: Upgrade CVS to the latest version on ROCm AMD Instinct GPU clusters using Makefile or pip from source on Linux.
  :keywords: CVS, ROCm, upgrade, install, AMD Instinct, GPU, AMD, pip, Makefile, Linux, cluster, update

**********************************************************
Upgrade Cluster Validation Suite (CVS) to the latest version
**********************************************************

Upgrade CVS after pulling the latest source from the repository. Follow the
method that matches how you originally installed CVS.

Identify how CVS was installed
==============================

.. include:: /_includes/identify.rst

CVS upgrade paths
=================

Follow the instructions for the method you used to install CVS.

If installed with ``make install``
----------------------------------

.. code:: bash

  cd /path/to/cvs/source
  git pull
  make install
  source .cvs_venv/bin/activate

If installed manually in a custom venv
--------------------------------------

.. code:: bash

  cd /path/to/cvs/source
  source /path/to/cvs_env/bin/activate
  git pull
  rm -rf dist
  python3 setup.py sdist
  pip install --upgrade dist/cvs*.tar.gz

If installed as a Docker image
------------------------------

Rebuild the image from the updated source:

.. code:: bash

  cd /path/to/cvs/source
  git pull
  docker build --tag cvs:local \
    --build-arg CVS_USER="$(id -un)" \
    --build-arg CVS_UID="$(id -u)" \
    --build-arg CVS_GID="$(id -g)" \
    .
  docker run --rm cvs:local --version

If upgrading from CVS 0.3.x or earlier, workspace directories written by an
older root-based image need to be re-owned. Replace ``/path/to/workspace`` with
the host directory mounted at the path passed to ``cvs run --workspace`` (for
example, the source mounted at ``/workspace``):

.. code:: bash

  sudo chown -R "$(id -u):$(id -g)" /path/to/workspace

The new image replaces the old one locally. If you use a named container (``cvs-head``), stop and remove it before rebuilding so the new image is used on the next ``docker run``.

Verify
======

Run the following commands to verify the upgrade. Activate the venv first if
you installed with Makefile or pip. For a Docker install, use
``docker run --rm cvs:local --version`` and ``docker run --rm cvs:local list``.

.. code:: bash

  cvs --version
  cvs list

Expected output (suite names and totals vary by version):

.. code:: text
  
  (.cvs_venv) user@head-node:~/cvs$ cvs --version
  cvs: 0.4.0

  (.cvs_venv) user@head-node:~/cvs$ cvs list

  Available Tests
  ================================================================================

  Package: cvs
  --------------------------------------------------------------------------------

    cvs.tests.health (4 test suites)
      • agfhc_cvs
      • csp_qual_agfhc
      • rvs_cvs
      • transferbench_cvs

    cvs.tests.health.install (3 test suites)
      • install_agfhc
      • install_rvs
      • install_transferbench

    cvs.tests.ibperf (2 test suites)
      • ib_perf_bw_test
      • install_ibperf_tools
  <<truncated>>
  ================================================================================
  Total: 61 test suites across 1 package(s)

If ``cvs --version`` prints the updated version number and ``cvs list`` shows available test suites, the upgrade was successful.

After upgrading from CVS 0.3.0
===============================

The CLI upgrade installs the new code, but inference suite configs changed in
0.4.0. Update them before running suites.

ATOM configs (required)
-----------------------

An unmodified CVS 0.3.0 ATOM config fails at load, naming each field that must
change. The quickest fix is to copy a shipped 0.4.0 sample and re-enter your
values:

.. code:: bash

  cvs config copy atom --output ~/cvs_workspace/

To update an existing config in place:

1. Restructure the top-level sections to ``server_params``, ``benchmark_params``,
   ``timeouts``, ``accuracy``, and ``thresholds``; move the ``driver`` field into
   an ``atom`` block.

2. Rename these result metric fields (the ``client.`` and ``gpu.`` prefixes are
   removed):

   - ``output_tput_per_gpu`` → ``output_throughput_per_gpu``
   - ``scaling.efficiency_pct`` → ``scaling_efficiency_pct``
   - ``mtp.acceptance_rate`` → ``spec_acceptance_rate``
   - ``mtp.empty_or_repeat_ratio`` → ``mtp_quality.empty_or_repeat_ratio``
   - ``accuracy.chat_template_ok`` → ``mtp_quality.chat_template_match``
   - ``accuracy.niah_pass_rate__<id>`` → ``pass_rate``

   Scripts that read ATOM result JSON must use the new names.

3. Remove keys that fail at load: ``benchmark_params.reuse_server_across_sweep``,
   ``platform.gpu_metrics_poll``, ``functional.api_smoke``,
   ``functional.health_check``, and ``platform.dmesg_scan``.

4. If you used ``--config_profile`` or ``CVS_CONFIG_PROFILE``, that flag is
   removed. The shipped single-node DeepSeek-R1, Qwen 3.5, and GLM-5.2 configs
   are now separate ``_single_perf`` and ``_single_mtp3`` files; point
   ``--config_file`` at the one you ran before (``perf`` was the default).

See the :ref:`ATOM configuration reference <atom-old-keys>` for the full
migration table.

vLLM configs
------------

A 0.3.0 vLLM config loads and runs in CVS 0.4.0, but logs one deprecation
warning per old key name. Update configs before the next run to remove the
warnings:

- Metric names changed in results, Run Decks, and threshold files: use
  ``p50_queue_time_ms``, ``p95_queue_time_ms``, ``p50_prefill_time_ms``,
  ``p95_prefill_time_ms``, and ``p50_decode_throughput``.
- Threshold specs: replace ``within`` and ``min_ratio`` with a ``min`` or
  ``max`` bound. A quoted accuracy value such as ``"0.75"`` still loads as a
  number, with a deprecation warning.

See the :ref:`vLLM configuration reference <vllm-thresholds>`.

SGLang configs
--------------

A 0.3.0 SGLang config loads and runs in CVS 0.4.0, but logs one deprecation
warning per old key name. The config format changed more extensively than vLLM:

- Use the shared inference field names; set ``server_params.nnodes`` to ``1``
  for single-node configs.
- Remove any mode flag — the test module picks single, distributed, or
  disaggregated automatically.
- Move lm-eval thresholds under ``accuracy.lm_eval`` and NIAH thresholds under
  ``accuracy.custom_eval``.
- Threshold specs: replace ``within`` and ``min_ratio`` with a ``min`` or
  ``max`` bound.
- Disaggregated configs: set the KV-transfer backend in
  ``server_params.kv_transfer_backend``.

A CVS 0.3.0 SGLang Run Deck shows as an incompatible baseline when compared
against a 0.4.0 run.

See the :ref:`SGLang configuration reference <sglang-metrics>`.

Next steps
==========

- :doc:`/how-to/test-suites/index` — run tests against the cluster
- :doc:`/install/install` — full installation reference for all methods
- :doc:`/install/uninstall` — uninstall or downgrade CVS
