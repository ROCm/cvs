.. meta::
  :description: Choose the right CVS test suite config template for your workload type on AMD Instinct GPU clusters: training, inference, health, or RCCL.
  :keywords: CVS, ROCm, configure, config_file, test suite, AMD Instinct, GPU, AMD, RCCL, training, inference, JSON

*************************************************************************
Choose a Cluster Validation Suite (CVS) config template for your workload
*************************************************************************

For the complete field-by-field schema for each test suite's config file, see :doc:`/reference/configuration-files/index`.
Use ``cvs config copy <path> --output <dest>`` to copy a template, or ``cvs config list <path>`` to browse templates in a directory. To list the configs for one suite or model, run ``cvs config list -l suite=<suite>`` or ``cvs config list -l model=<model>``; see :doc:`/how-to/find-suites-and-configs`.

Platform, health, RCCL, and other diagnostic/network configs use fixed filenames (see :ref:`burn-in` and :ref:`network`). :ref:`training` and :ref:`inference` workloads use the naming patterns in their respective sections.

Threshold pairs
===============

Some training and inference suites ship a matching threshold file for each config: the same basename with ``_threshold`` inserted before ``.json`` (for example ``…_single_threshold.json``). 
Copy both files and keep them in the same directory. The config references its threshold file through a ``threshold_json`` field.

.. _burn-in:

Burn-in and diagnostics
=======================

The following suites are available for burn-in and diagnostic workloads:

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Suite
     - Config location
     - List or README
   * - Platform
     - ``input/config_file/platform/host_config.json``
     - ``cvs config list platform``
   * - Version compatibility
     - ``input/config_file/version_matrix/version_compatibility_check.json``
     - ``cvs config list version_matrix``
   * - Health
     - ``input/config_file/health/health_config.json``
     - ``cvs config list health``
   * - Preflight
     - ``input/config_file/preflight/preflight_config.json``
     - ``cvs config list preflight``

       `README_preflight_config.md <https://github.com/ROCm/cvs/blob/main/cvs/input/config_file/preflight/README_preflight_config.md>`_

.. _network:

Network
=======

The following suites are available for network testing:

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Suite
     - Config location
     - List or README
   * - IB Perf
     - ``input/config_file/ibperf/ibperf_config.json``
     - ``cvs config list ibperf``
   * - RCCL
     - - ``input/config_file/rccl/rccl_config.json``
       - ``input/config_file/rccl/mi300x_rccl_single_node_config.json`` (single-node guide bars)
       - ``input/config_file/rccl/mi350x_rccl_single_node_config.json`` (single-node guide bars)
     - ``cvs config list rccl``
   * - MORI
     - ``input/config_file/mori/mi35x_mori_config.json``
     - ``cvs config list mori``

.. _training:

Training
========

Training workload templates use:

.. code:: text

  {gpu}_{framework}_{model}_{mode}.json

Each segment in the filename has a defined meaning.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Segment
     - Meaning
   * - ``{gpu}``
     - Target GPU architecture — for example ``mi300x``, ``mi325x``, ``mi355x``, or ``mi3xx``.
   * - ``{framework}``
     - Training stack — for example ``jaxmaxtext``, ``megatron``, and ``torchtitan``.
   * - ``{model}``
     - Model identifier — for example ``llama3_1_70b``, ``llama-3.1-8b``, and ``deepseek-v2-lite``.
   * - ``{mode}``
     - Topology — ``single`` (one node) or ``distributed`` (multi-node).

Example filenames
-----------------

.. code:: text

  input/config_file/training/jaxmaxtext/
  ├── mi3xx_jaxmaxtext_llama-3.3-70b_single.json
  └── mi3xx_jaxmaxtext_llama-3.3-70b_distributed.json

``mi3xx_jaxmaxtext_llama-3.3-70b_distributed.json`` → ``mi3xx`` · ``jaxmaxtext`` · ``llama-3.3-70b`` · ``distributed``.

Available suites
----------------

Training suites and their config template paths are listed below.

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Suite
     - Config location
     - List or README
   * - JAX MaxText
     - | ``input/config_file/training/jaxmaxtext/``
       | ``mi{gpu}_jaxmaxtext_{model}_{single|distributed}.json``
       | ``mi{gpu}_jaxmaxtext_{model}_{single|distributed}_threshold.json``
     - ``cvs config list training/jaxmaxtext``

       `Config README <https://github.com/ROCm/cvs/blob/main/cvs/input/config_file/training/jaxmaxtext/README.md>`_
   * - Megatron
     - - ``input/config_file/training/megatron/``
       - MI300X/MI325X:

         - ``mi3xx_megatron_{model}_{single|distributed}.json``
         - ``mi300x_*`` and ``mi325x_*`` threshold files

       - MI355X:

         - Llama 3.1 8B and Llama 3.3 70B ``*_single.json``
         - ``mi355x_*`` thresholds

       - ``NNODES`` is not in JSON
       - ``container.env`` NIC values include examples plus ``<changeme>``
     - ``cvs config list training/megatron``

       :doc:`Config reference </reference/configuration-files/training/megatron>`
   * - TorchTitan
     - | ``input/config_file/training/torchtitan/``
       | ``mi{gpu}_torchtitan_{model}_{single|distributed}.json``
       | ``mi{gpu}_torchtitan_{model}_{single|distributed}_threshold.json``
     - ``cvs config list training/torchtitan``

       :doc:`Schema reference </reference/configuration-files/training/torchtitan>`
   * - Aorta
     - | ``input/config_file/benchmark/aorta/``
       | ``mi3xx_aorta_profile_overlap_2gpu_{single|distributed}.json``
     - ``cvs config list benchmark/aorta``

.. _inference:

Inference
=========

Inference templates use one of two filename patterns:

.. code:: text

  {gpu}_{framework}_{model}_{mode}.json
  {gpu}_{framework}_{model}_{precision}_{mode}.json

Use the second form when precision (``fp8``, ``mxfp4``, ``bf16``, and similar) is a separate token after the model name.

Each segment in the filename has a defined meaning.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Segment
     - Meaning
   * - ``{gpu}``
     - Target GPU architecture — for example ``mi300x``, ``mi30x``, ``mi355x``.
   * - ``{framework}``
     - Inference stack — for example ``atom``, ``vllm``, ``sglang``, ``pytorch_xdit``.
   * - ``{model}``
     - Model identifier — for example ``llama_70b``, ``deepseek-r1``, ``flux1_dev``, ``gpt-oss-120b``.
   * - ``{precision}``
     - Optional quantization or dtype token — for example ``fp8``, ``mxfp4``. Omitted when precision is part of ``{model}`` or not applicable.
   * - ``{mode}``
     - Topology or workload shape — ``single``, ``distributed``, or ``disaggregated`` (SGLang).

Example filenames
-----------------

Without ``{precision}``:

.. code:: text

  input/config_file/inference/xdit/
  ├── mi3xx_pytorch_xdit_flux1_dev_single.json
  └── mi3xx_pytorch_xdit_wan22_14b_single.json

``mi3xx_pytorch_xdit_flux1_dev_single.json`` → ``mi3xx`` · ``pytorch_xdit`` · ``flux1_dev`` · ``single``.

With ``{precision}``:

.. code:: text

  input/config_file/inference/vllm/
  ├── mi3xx_vllm_llama33-70b_fp8_single.json
  └── mi3xx_vllm_llama33-70b_fp8_distributed.json

``mi3xx_vllm_llama33-70b_fp8_single.json`` → ``mi3xx`` · ``vllm`` · ``llama33-70b`` · ``fp8`` · ``single``.

Available suites
----------------

Inference suites and their config template paths are listed below.

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - Suite
     - Config location
     - List or README
   * - ATOM
     - ``input/config_file/inference/atom/`` — ``mi3xx_atom_…`` and ``mi355x_atom_…`` configs. ``mi3xx_*`` configs pair with ``mi325x_*_threshold.json`` siblings; ``mi355x_*`` configs pair with ``mi355x_*_threshold.json``. Native Qwen thresholds omit ``_single`` in the filename.
     - - ``cvs config list inference/atom``
       - :doc:`How-to guide </how-to/test-suites/inference/atom>`
       - :doc:`Config reference </reference/configuration-files/inference/atom>`
   * - vLLM
     - ``input/config_file/inference/vllm/`` — ``mi3xx_vllm_{model}_{precision}_{single|distributed}.json`` plus sibling ``mi325x_*_threshold.json`` files
     - - ``cvs config list inference/vllm``
       - :doc:`How-to guide </how-to/test-suites/inference/vllm>`
       - :doc:`Config reference </reference/configuration-files/inference/vllm>`
   * - SGLang
     - ``input/config_file/inference/sglang/`` — ``mi{gpu}_sglang_{model}_{single|distributed|disaggregated}.json``
     - - ``cvs config list inference/sglang``
   * - xDiT
     - ``input/config_file/inference/xdit/`` — ``mi{gpu}_pytorch_xdit_{model}_{single|distributed}.json``
     - - ``cvs config list inference/xdit``
