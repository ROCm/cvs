.. meta::
  :description: Run AMD Node Check (ANC) CPU and GPU diagnostic tests across every node in a CVS-managed AMD Instinct GPU cluster to verify hardware health.
  :keywords: CVS, ANC, AMD Node Check, AMD, GPU, AMD Instinct, ROCm, diagnostic, burn-in, CPU, HBM, DIMM

*****************************************************
Run AMD Node Check (ANC) CPU and GPU diagnostic tests
*****************************************************

AMD Node Check (ANC) runs CPU and GPU diagnostic groups on every node in the cluster (the CPU groups include the DIMM/UMC groups), plus individual ANC items. CVS installs ANC when needed, invokes each group as ``sudo ./anc.py -g <group>`` (and each individual item as ``sudo ./anc.py -i <item>``), and collects logs and HTML reports.

ANC requires **root**. The runner must have passwordless SSH and passwordless ``sudo`` on every target node. Without passwordless ``sudo``, group runs and log collection fail.

.. _anc-set-up-config:

Set up config
=============

1. Copy the ANC configuration file:

   .. code:: bash

     cvs config copy anc/anc_config.json --output ~/cvs_workspace/anc/anc_config.json

2. Optionally set the install-related keys (all three are optional):

   - ``anc_release_url`` — URL of the ANC release archive to download and install. Set it only when ANC must be installed (absent on a node, or below ``anc_version`` with a URL new enough to upgrade); leave blank when ANC is preinstalled.
   - ``anc_version`` — optional minimum ANC version. When set, a node below it is upgraded only if ``anc_release_url`` can satisfy it; otherwise the ``anc_installation`` suite fails, while the group/item suites proceed with the installed version.

3. Optionally set ``ANC_INSTALL_PATH`` for relocatable **tar** installs; each suite also probes this path for an existing install. Deb and rpm packages ignore this key and always install under ``/opt/amdtools``.

4. When ROCm is not installed at ``/opt/rocm``, set ``ROCM_PATH`` in the cluster file ``env_vars`` so ANC resolves its ROCm libraries and tools. If a spawned tool still reports it cannot open a ROCm library (for example ``librocblas.so.5: cannot open shared object file``), add that ROCm ``lib`` directory to ``LD_LIBRARY_PATH`` in ``env_vars`` as well.

   For ROCm installed at ``/opt/rocm-7.0``, the cluster file reads:

   .. code:: json

       "env_vars": {
           "ROCM_PATH": "/opt/rocm-7.0",
           "LD_LIBRARY_PATH": "/opt/rocm-7.0/lib"
       }

   ANC runs under ``sudo``, which discards the exported values, so the ANC suites forward these names into the ANC process:

   - ``PATH``, ``LD_LIBRARY_PATH`` and ``PYTHONPATH`` keep the value root already had and have only the entries you configured appended, so the sudoers ``secure_path`` stays in front and the rest of your login search path is not handed to a root process. Because of that, an entry written as a prepend (``/opt/tools/bin:$PATH``) still lands **after** root's entries here; it cannot override them. Every other name replaces its value, and a blank value is not forwarded.
   - The run also invokes ``sudo printenv`` (to read root's own search path) and ``sudo env ... ./anc.py``, so a sudoers rule that permits only ``anc.py`` is not enough once ``env_vars`` is set. Permit ``env`` and ``printenv`` as well. If they are not permitted, CVS logs a warning and runs ANC without forwarding, exactly as it did before ``env_vars`` was set. If ``printenv`` is denied, CVS logs a warning and leaves ``PATH`` alone rather than narrowing root's, so the configured ``PATH`` entries do not take effect.

   See :doc:`/reference/cluster/cluster-file` for the field itself.

5. Optionally set ``anc.extra_args`` in ``anc_config.json`` to pass extra ``anc.py`` CLI options before ``-g <group>`` / ``-i <item>`` on every run (for example, to skip host system-setting changes on nodes where E-SMI is unavailable):

   .. code:: json

       "extra_args": ["--syssettings-skip"]

   Each list entry is parsed with shell-word splitting (so both ``["--flag", "value"]`` and ``["--flag value"]`` work) and each word is shell-quoted before execution. Leave ``extra_args`` empty (default) to run ``anc.py`` with no extra options.

For the complete field reference including release URL, install path, ``extra_args``, and log collection options, see :doc:`/reference/configuration-files/burn-in-diag/anc`.

.. _anc-run-tests:

Run tests
=========

List the install suite and the CPU and GPU group suites:

.. code:: bash

  cvs list anc_installation
  cvs list anc_test_cpu
  cvs list anc_test_gpu
  cvs list anc_test_gemm          # and the other per-family item suites

Install ANC
~~~~~~~~~~~

Every CPU group, GPU group, and individual-item run installs ANC as a session-cached pre-task, so a separate install step is optional. Run ``anc_installation`` when you want to install or refresh ANC without running a validation group:

.. code:: bash

  cvs run anc_installation \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/anc/anc_config.json \
    --capture=tee-sys -vvv -s

CPU groups
~~~~~~~~~~

``cvs list anc_test_cpu`` reports one ``test_<group>`` function per CPU group:

.. code:: text

  Available tests in anc_test_cpu:
    - test_cpu_content_check
    - test_cpu_mfg_l10
    - test_weighted_sanity
    - test_dimm_content_check
    - test_dimm_mfg_l10
    - test_dimm_weighted_sanity

The DIMM/UMC groups are part of ``anc_test_cpu`` because ANC reports them under the CPU device.

Run every CPU group (install once, then each group as its own test):

.. code:: bash

  cvs run anc_test_cpu \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/anc/anc_config.json \
    --capture=tee-sys -vvv -s

Run a single group by function name:

.. code:: bash

  cvs run anc_test_cpu test_cpu_mfg_l10 \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/anc/anc_config.json

GPU groups
~~~~~~~~~~

``cvs list anc_test_gpu`` reports one ``test_<group>`` function per GPU group:

.. code:: text

  Available tests in anc_test_gpu:
    - test_gpu_content_check
    - test_gpu_mfg_l10
    - test_hbm_lvl1
    - test_hbm_lvl2
    - test_hbm_lvl3
    - test_hbm_lvl4
    - test_hbm_lvl5

Run every GPU group:

.. code:: bash

  cvs run anc_test_gpu \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/anc/anc_config.json \
    --capture=tee-sys -vvv -s

Run a single GPU group:

.. code:: bash

  cvs run anc_test_gpu test_hbm_lvl1 \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/anc/anc_config.json

Individual items
~~~~~~~~~~~~~~~~

Individual ANC items are exposed as per-family suites, each item its own
``test_<item>`` function run as ``sudo ./anc.py -i <item>``:

- ``anc_test_computerocker`` (24 items)
- ``anc_test_memrocker`` (10 items)
- ``anc_test_oblex`` (8 items)
- ``anc_test_gemm`` (3 items)
- ``anc_test_xgmi`` (3 items)
- ``anc_test_ualink`` (3 items)
- ``anc_test_pcie`` (3 items)
- ``anc_test_babel`` (2 items)
- ``anc_test_basic`` (18 one-off items: ``test_ampttk``, ``test_hdrt``,
  ``test_no_op``, ``test_sdma_bidi_peak``, and others)

``cvs list anc_test_<family>`` reports a suite's items; the per-family lists
live in |cvs-lib-anc-lib-py|_.

Run a whole item family:

.. code:: bash

  cvs run anc_test_gemm \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/anc/anc_config.json \
    --capture=tee-sys -vvv -s

Run a single item:

.. code:: bash

  cvs run anc_test_gemm test_gemm_fp8_trig \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/anc/anc_config.json

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`/how-to/run-on-managed-compute` for guidance on running ANC on managed compute.

Pass and fail
=============

A node passes only when ANC started (a ``Log directory`` line is present), ``console.log`` was collected, and the **final** return-code line in ``console.log`` is ``ANC_SUCCESS [0]``. Failures on multiple nodes are aggregated into a single test failure.

Logs land under ``<run_dir>/anc_logs/<ip>_<hostname>/<test_name>/<timestamp>/``.
``cvs run`` also writes the pytest HTML report and text log described in :ref:`pytest-html-report-and-bundle`.


.. |cvs-lib-anc-lib-py| replace:: ``cvs/lib/anc_lib.py``
.. _cvs-lib-anc-lib-py: https://github.com/ROCm/cvs/blob/main/cvs/lib/anc_lib.py
