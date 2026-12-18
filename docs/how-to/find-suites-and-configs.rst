.. meta::
  :description: Find the CVS test suites that run on your GPU and scheduler, and the sample configs for a suite or model, with cvs list and cvs config list selectors.
  :keywords: CVS, ROCm, cvs list, cvs config list, cvs config copy, selector, platform, scheduler, model, AMD Instinct

******************************************
Find suites and configs for your cluster
******************************************

Before you write a cluster file or edit a config, find out which test suites run on your
cluster and which sample configs go with them. ``cvs list`` and ``cvs config list`` filter
both by GPU, scheduler, suite, and model. Neither command needs a cluster file.

List the suites for your GPU and scheduler
==========================================

Pass ``-l`` with the GPU (``platform``) and, if you launch CVS from Slurm or SPUR, the
``scheduler``. Add ``category`` to narrow the list:

.. code-block:: console

   $ cvs list -l platform=mi355x,scheduler=slurm,category=rccl
   PACKAGE  CATEGORY  SUITE               PLATFORMS  SCHEDULERS
   cvs      rccl      install_rccl_tests  mi355x     slurm
   cvs      rccl      rccl_acceptance     mi355x     slurm
   cvs      rccl      rccl_pairwise       mi355x     slurm
   cvs      rccl      rccl_perf           mi355x     slurm
   cvs      rccl      rccl_regression     mi355x     slurm

Use ``scheduler=bare_metal`` when you run CVS over SSH from a head node. Separate several
terms with commas; a suite is listed only when it matches all of them.

Suites that are beta on your GPU or scheduler are hidden, and one line on stderr says how
many. To list them, see :doc:`/how-to/use-beta-features`. ``cvs run`` applies the same
statuses, so it stops before a suite that this command does not list.

List the configs for a suite or model
=====================================

``cvs config list -l`` lists the sample test configs and the threshold file each one uses.
Filter by ``suite``, ``platform`` or ``model``:

.. code-block:: console

   $ cvs config list -l suite=rccl_perf
   CONFIG                                    THRESHOLD  SUITES
   rccl/mi300x_rccl_single_node_config.json  -          rccl_perf
   rccl/mi350x_rccl_single_node_config.json  -          rccl_perf
   rccl/rccl_config.json                     -          rccl_pairwise,rccl_perf,rccl_regression

.. code:: bash

  cvs config list -l platform=mi355x,model=deepseek-r1-0528

A config with no GPU prefix in its file name serves every platform. ``model`` ignores case,
separators and any ``org/`` prefix. For help choosing between configs, see
:doc:`/how-to/configure/test-suite-config/pick-config-file`.

Copy the configs to your workspace
==================================

``cvs config copy -l`` copies the configs that ``cvs config list -l`` lists, with their
threshold files, and keeps the directory layout:

.. code:: bash

  cvs config copy -l suite=rccl_perf --output ~/cvs_workspace/

Then replace every ``<changeme>`` value; see :doc:`/how-to/configure/test-suite-config/index`.
To fill the fields that are facts about your nodes automatically inferred from a golden node
(a node you trust), see :doc:`/how-to/configure/test-suite-config/detect-cluster-facts` (beta).

Find the values a selector accepts
==================================

``--show-selectors`` lists each selector key with the values found in the suites or configs that match
``-l``. Use it to see what is available, then add the value you want to ``-l``.

For example, to find a Megatron config for MI325X, first list the models that
``megatron_distributed`` has configs for on that GPU:

.. code-block:: console

   $ cvs config list --show-selectors -l suite=megatron_distributed,platform=mi325x
   KEY       VALUES
   suite     megatron_distributed
   platform  mi300x,mi325x,mi350x,mi355x
   model     deepseek-v2-lite,llama-3.1-405b,llama-3.1-8b,llama-3.3-70b

Then add the model you want to the same filter to get its config file:

.. code-block:: console

   $ cvs config list -l suite=megatron_distributed,platform=mi325x,model=llama-3.1-405b
   CONFIG                                                            MODEL           THRESHOLD                                                             SUITES                PLATFORMS
   training/megatron/mi3xx_megatron_llama-3.1-405b_distributed.json  llama-3.1-405b  mi325x_megatron_llama-3.1-405b_distributed_threshold.json <changeme>  megatron_distributed  mi300x,mi325x,mi350x,mi355x

The ``platform`` row lists every GPU the matching configs serve, not only the one you
filtered on. ``cvs list --show-selectors`` works the same way for suites. Without ``-l``,
both list every value.

An unknown value fails and names the closest known one.

To see why a suite is missing from a filtered list, add ``-o wide``. It shows each suite's
status on every GPU and scheduler: a name with no suffix is supported, other names carry their
status, for example ``mi300x(beta)``, and ``all`` stands for every name not listed with a status.
For configs, ``-o wide`` shows each config's model, threshold file, suites and platforms.
For scripts, use ``-o json`` or ``-o yaml``: the same fields as ``wide``, with no character limit.

For every option and output column, see :doc:`/reference/cli/cvs-run`.
