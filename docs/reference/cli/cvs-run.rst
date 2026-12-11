.. meta::
  :description: Complete reference for the CVS command-line interface, covering cvs run, cvs consolidate-report, cvs exec, cvs scp, cvs list, cvs monitor, and cvs generate commands.
  :keywords: CVS, CLI, cvs run, cvs consolidate-report, cvs exec, cvs scp, cvs list, cvs monitor, cvs generate, ROCm, cluster, JSON

*********************************************************************
Cluster Validation Suite (CVS) command-line interface (CLI) reference
*********************************************************************

Complete option reference for all ``cvs`` commands. For step-by-step usage,
see the how-to guides linked at the end of each section.

Top-level commands
==================

CVS provides the following top-level commands.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Command
     - Description
   * - ``cvs generate``
     - Generate configuration files or templates.
   * - ``cvs config``
     - Browse and copy bundled configuration templates.
   * - ``cvs run``
     - Run a test suite (wrapper over pytest).
   * - ``cvs consolidate-report``
     - Combine the Run Decks of many runs into one report zip.
   * - ``cvs list``
     - List available tests.
   * - ``cvs monitor``
     - Cluster health monitoring.
   * - ``cvs exec``
     - Execute a command on all cluster nodes.
   * - ``cvs scp``
     - Copy files to cluster nodes in parallel.

``cvs generate``
================

Run ``cvs generate`` with no arguments to list available generators.

Subcommands: ``cluster_json``, ``heatmap``.

``cluster_json``
----------------

Generate a cluster JSON file from a host list.

Required options (one host source plus credentials):

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--input_hosts_file PATH`` **or** ``--hosts HOSTS``
     - Host list: file with one IP/hostname per line, or comma-separated list. Supports ranges such as ``192.168.1.10-20`` and ``hostname[1-10]``.
   * - ``--output_json_file PATH``
     - Output cluster JSON path.
   * - ``--username USER``
     - SSH username for cluster nodes.
   * - ``--key_file PATH``
     - SSH private key file.

Optional:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--head_node IP``
     - Head node IP (defaults to the first host)

See :doc:`/how-to/configure/cluster-config`.

``heatmap``
-----------

Generate an RCCL performance heatmap HTML report from actual vs reference JSON.

Required options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``-a PATH``, ``--actual PATH``
     - Actual results JSON (RCCL graph format).
   * - ``-r PATH``, ``--reference PATH``
     - Golden reference JSON.

Optional options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``-o PATH``, ``--output PATH``
     - Output HTML path (default: ``/tmp/rccl_heatmap_<timestamp>.html``).
   * - ``-t TITLE``, ``--title TITLE``
     - Chart title (default: ``RCCL Performance Heatmap``).
   * - ``--metadata``
     - Include metadata table (actual JSON must have a ``metadata`` key).
   * - ``--no-data-table``
     - Omit the data table from the HTML report.

See :doc:`/how-to/test-suites/network/rccl`.

``cvs config``
==============

Browse and copy bundled configuration templates for test suites and cluster
files. Subcommands: ``list-dirs``, ``list``, ``copy``.

``list-dirs [path]``
--------------------

List config directories grouped by category (``config_file_dirs:``, ``cluster_file_dirs:``, ``env_file_dirs:``). Optional ``path`` scopes to a subtree (for example ``training``).

``list [path]``
---------------

List template files grouped by parent directory. Optional ``path`` scopes to a subdirectory or file prefix (for example ``platform``, ``rccl``).

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``-l``, ``--selector KEY=VALUE[,KEY=VALUE]``
     - List only the sample test configs that match every term. Keys: ``suite``, ``platform`` and ``model``. A config with no GPU prefix in its file name (``mi300x_``, ``mi35x_``, ``mi3xx_``) serves every platform. ``model`` matches the model name exactly, ignoring case, separators and any path or ``org/`` prefix, or any name the support matrix lists for it.
   * - ``-o``, ``--output-format FORMAT``
     - ``wide``, ``json`` or ``yaml``: list each sample config with its model, threshold file, suites and platforms.
   * - ``--show-selectors``
     - List each selector key with the values that occur in the listed configs. ``wide`` cuts long lists; ``json`` and ``yaml`` list every value.

Without ``-l`` or ``-o``, the output is unchanged from 0.3.0. With ``-l`` alone, a table shows ``CONFIG`` and ``THRESHOLD`` plus a column for each filtered key; ``-o wide`` shows every column. With ``-l`` or ``-o``, only sample test configs are listed: no threshold files as rows and no cluster file templates. A suite hidden by its status (see :ref:`cli-suite-support-status`) contributes no configs; with ``-l suite=`` a note names the switch that shows them. An unknown value fails, naming the closest known one. ``-o json`` and ``-o yaml`` are for scripts: the same fields as ``wide``, with no value cut. ``--show-selectors`` lists the suites, platforms and models ``-l`` accepts.

.. code-block:: console

   $ cvs config list -l model=gpt-oss-120b
   CONFIG                                                         MODEL         THRESHOLD
   inference/atom/mi3xx_atom_vllm_gpt-oss-120b_mxfp4_single.json  gpt-oss-120b  mi325x_atom_vllm_gpt-oss-120b_mxfp4_single_threshold.json
   inference/vllm/mi3xx_vllm_gpt-oss-120b_mxfp4_single.json       gpt-oss-120b  mi325x_vllm_gpt-oss-120b_mxfp4_single_threshold.json

``copy [path] --output PATH``
-----------------------------

Copy bundled templates into your workspace.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--output PATH``
     - Destination file or directory (**required**).
   * - ``--all``
     - Copy all templates, preserving directory structure.
   * - ``--force``
     - Overwrite existing destination files.
   * - ``-l``, ``--selector KEY=VALUE[,KEY=VALUE]``
     - Copy the sample configs ``cvs config list -l`` lists, with the threshold file each one names, preserving directory structure. Cannot be combined with ``path`` or ``--all``.

Positional ``path`` is optional: omit for bulk operations with ``--all`` or ``-l``; specify a template path for a single-file copy (for example ``platform/host_config.json``).

See :doc:`/how-to/configure/test-suite-config/index` and :doc:`/how-to/configure/cluster-config`.

``cvs run``
===========

Positional arguments: ``test [function ...]`` — suite name and optional test function names.

Required options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--config_file PATH``
     - Suite-specific test configuration JSON.

Conditionally required options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--cluster_file PATH``
     - Cluster JSON: nodes, SSH credentials, and the ``orchestrator`` key. Suites differ on whether they follow that key; see :doc:`/reference/cluster/cluster-file`. Required unless ``cvs run`` is launched as a Slurm/SPUR job step; then CVS writes ``<run_dir>/cluster_agents.json`` and an optional file supplies extra metadata. See :doc:`/how-to/run-on-managed-compute`.

Optional options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--workspace PATH``
     - Shared-filesystem root; run dir is ``<workspace>/cvs_runs/<run_id>``. Falls back to ``$CVS_WORKSPACE``, then the venv parent directory. Every scheduler-managed run must set this or ``CVS_WORKSPACE`` to storage shared by all nodes. HTML and log reports default to this run directory.
   * - ``--html PATH``
     - Pytest HTML report path. Defaults to ``<run_dir>/<test-file-stem>.html`` (self-contained). Parent directories are created automatically.
   * - ``--no-html``
     - Do not pass ``--html`` to pytest (overrides auto-derive).
   * - ``--self-contained-html``
     - Embed CSS and images in the HTML report. Implied when the HTML path is auto-derived.
   * - ``--log-file PATH``
     - Text log file. Defaults to ``<run_dir>/<test-file-stem>.log``. Parent directories are created automatically. Console logging is unaffected.
   * - ``--no-log-file``
     - Do not write a pytest log file.
   * - ``--log-level LEVEL``
     - ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``, ``CRITICAL``.
   * - ``--capture MODE``
     - ``no``, ``tee-sys``, ``tee-merged``, ``fd``, ``sys``.

Omit ``--html`` and ``--log-file`` to use the run-directory defaults. Pass either flag with a path to override. ``--no-html`` and ``--no-log-file`` suppress generation.

All other pytest flags pass through. Run ``pytest --help`` for the full list.

``CVS_SCHEDULER`` overrides scheduler detection with ``spur``, ``slurm`` or
``bare_metal``. ``CVS_WORKSPACE`` supplies the workspace when ``--workspace``
is omitted. See :doc:`/how-to/run-on-managed-compute` for managed runs.

Before it starts, ``cvs run`` checks the suite's status (see
:ref:`cli-suite-support-status`) on the detected scheduler and on the GPU of the
cluster file's first node, or of the local node in a Slurm or SPUR job step. It
stops when the suite is unsupported there, when it needs ``CVS_BETA=1`` or
``CVS_PREVIEW=1`` and that is not set, or when the GPU is not recognized. The
error names the status and the metadata file that sets it, or the GPU's PCI IDs.
Set ``CVS_SUITE_GATE=OFF`` to print the reason and run anyway.

Once the container is up, the training and inference suites also check the model against the nodes' GPU architecture and ROCm version. ``CVS_SUPPORT_MATRIX_GATE=OFF`` logs a violation and continues instead of stopping; see :doc:`/how-to/test-suites/support-matrix-gate`.

See :doc:`/how-to/test-suites/index`.

``cvs consolidate-report``
==========================

Combine the Run Decks under one or more run directories into one report zip.

Required options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--log-dir DIR[,DIR...]``
     - Directory to search recursively for Run Decks, in run folders and in ``cvs run`` zip bundles. Separate several directories with commas.

Optional options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--output DIR``
     - Directory for ``consolidated_report_<YYYY-mm-ddTHHMMSS>.zip``. Defaults to the ``--log-dir`` directory, or the current directory when several are given.

Exits 0 when it writes the report, whatever the verdict, and 1 when a directory does not exist, no Run Deck is found, or the zip cannot be written. The verdict is in ``summary.json`` inside the zip.

See :ref:`consolidated-report`.

``cvs list``
============

Positional argument: ``[test]`` — optional suite name.

Optional options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--cluster_file PATH``
     - Cluster file for parameterized test collection.
   * - ``--config_file PATH``
     - Config file for parameterized test collection.
   * - ``-l``, ``--selector KEY=VALUE[,KEY=VALUE]``
     - List only the suites that match every term. Keys: ``platform`` (for example ``mi355x``), ``scheduler`` (``bare_metal``, ``slurm``, ``spur``, ``kubernetes``; aliases ``baremetal`` and ``k8s``) and ``category`` (for example ``inference``, which also matches ``inference/vllm``).
   * - ``-o``, ``--output-format FORMAT``
     - ``wide``, ``json`` or ``yaml``: show each suite's status per platform and scheduler. With a suite name, adds the suite's statuses to its test list.
   * - ``--show-selectors``
     - List each selector key with its values among the listed suites. ``wide`` cuts long lists; ``json`` and ``yaml`` list every value. Cannot be combined with a suite name.

With no arguments, lists all suites (same catalog as ``cvs run`` with no arguments). With a suite name, lists test functions in that suite. Both outputs are unchanged from 0.3.0.

With ``-l`` alone, a table shows ``PACKAGE``, ``CATEGORY`` and ``SUITE``, plus ``PLATFORMS`` or ``SCHEDULERS`` when that key is filtered. ``-o wide`` shows every column; a name without a suffix is supported, others carry their status, and ``all`` stands for every supported name. ``-o json`` and ``-o yaml`` are for scripts: the same fields as ``wide``, with no value cut. An unknown value fails, naming the closest known one.

.. code-block:: console

   $ cvs list -l platform=mi325x,category=training
   2 suites hidden; set CVS_BETA=1 to show them
   PACKAGE  CATEGORY                 SUITE                       PLATFORMS
   cvs      training/jaxmaxtext      jaxmaxtext_distributed      mi325x
   cvs      training/jaxmaxtext      jaxmaxtext_single           mi325x
   cvs      training/megatron        megatron_distributed        mi325x
   cvs      training/megatron        megatron_single             mi325x
   cvs      training/pytorch_vision  pytorch_vision_distributed  mi325x
   cvs      training/pytorch_vision  pytorch_vision_single       mi325x

   $ CVS_BETA=1 cvs list -l platform=mi300x,category=training/torchtitan
   PACKAGE  CATEGORY             SUITE                   PLATFORMS
   cvs      training/torchtitan  torchtitan_distributed  mi300x(beta)
   cvs      training/torchtitan  torchtitan_single       mi300x(beta)

Run ``--show-selectors`` first to see the values ``-l`` accepts:

.. code-block:: console

   $ cvs list -l category=training --show-selectors
   KEY        VALUES
   platform   mi300x,mi325x,mi350x,mi355x,...
   scheduler  bare_metal (baremetal),slurm,spur,kubernetes (k8s)
   category   training,training/jaxmaxtext,training/megatron,training/pytorch_vision,training/torchtitan

.. _cli-suite-support-status:

Suite support status
--------------------

Each suite has a status on every platform and scheduler:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Status
     - Listed by ``cvs list -l`` and ``cvs config list -l``, and run by ``cvs run``
   * - ``supported``
     - Always.
   * - ``beta``
     - When ``CVS_BETA=1`` is set.
   * - ``preview``
     - When ``CVS_PREVIEW=1`` is set.
   * - ``unsupported``
     - Never.

When a filter hides suites, one line on stderr gives their count and the switch that shows them. ``-o`` without ``-l`` shows every status.

See :doc:`/how-to/test-suites/index`.

``cvs monitor``
===============

Run ``cvs monitor`` with no arguments to list available monitors.

Subcommand: ``check_cluster_health``

``check_cluster_health`` accepts the following options.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--cluster_file PATH``
     - Cluster JSON (recommended; takes precedence over ``CLUSTER_FILE``).
   * - ``--iterations N``
     - Number of check iterations.
   * - ``--time_between_iters SECONDS``
     - Sleep between iterations.
   * - ``--report_file PATH``
     - Output HTML report path (default: ``cluster_report.html`` in the current directory).

Deprecated (use ``--cluster_file`` instead): ``--hosts_file``, ``--username``, ``--password``, ``--key_file``.

See :doc:`Health reports </how-to/monitor/health-reports/index>` and :doc:`Live dashboards </how-to/monitor/live-dashboards/index>`.

``cvs exec``
============

Run a shell command on all cluster nodes (or a selected subset) in parallel
over SSH and print the output grouped by node.

Required options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--cmd COMMAND``
     - Shell command to run on selected nodes.

Optional options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--cluster_file PATH``
     - Cluster JSON (or set ``CLUSTER_FILE``).
   * - ``--target {computes,switches,all}``
     - ``computes`` (default), ``switches``, or both.
   * - ``--timeout SECONDS``
     - Per-node command output timeout (default: ``30``).
   * - ``--connect-timeout SECONDS``
     - Per-node SSH connect timeout (default: ``15``).
   * - ``--json``
     - Emit structured JSON on stdout.
   * - ``--verbose``, ``-v``
     - Show SSH connection diagnostics.

See :doc:`/how-to/execute-cluster-commands`.

``cvs scp``
===========

Copy a local file or directory to the same path on every cluster node in
parallel.

Required options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--file PATH``
     - Local file or directory to copy.

Optional options:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Option
     - Description
   * - ``--dest PATH``
     - Remote destination (defaults to the same path as the source).
   * - ``--recurse``
     - Copy directories recursively.
   * - ``--cluster_file PATH``
     - Cluster JSON (or set ``CLUSTER_FILE``).
   * - ``--parallel N``
     - Parallel SCP operations (default: ``20``).

See :doc:`/how-to/copy-to-cluster` for more information.
