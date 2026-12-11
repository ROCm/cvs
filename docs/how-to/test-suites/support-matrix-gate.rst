.. meta::
  :description: How the CVS support matrix gate stops a training or inference run on an unsupported GPU architecture or ROCm version, and how to turn it off with CVS_SUPPORT_MATRIX_GATE.
  :keywords: CVS, ROCm, support matrix, CVS_SUPPORT_MATRIX_GATE, test_support_matrix_gate, GPU architecture, MXFP4, training, inference, AMD Instinct

**********************************************
Check model support before a run
**********************************************

The training and inference suites check, before any workload runs, that the framework and model are supported on the GPU architecture and ROCm version of the nodes. When they are not, the run stops with a message that names the problem, instead of failing later with an unclear error. For example, the check stops an MXFP4 run on MI300X or MI325X.

The check is the ``test_support_matrix_gate`` stage of these suites:

- Training: ``jaxmaxtext``, ``megatron``, ``torchtitan``, ``pytorch_vision`` and ``pytorch_training``, single-node and distributed.
- Inference: ``vllm``, ``sglang``, ``atom`` and ``xdit``.

It runs right after the container is launched and before the first workload stage, so it reads the ROCm version inside the container the workload will use.

What the gate checks
====================

The suite gives the gate its framework, the model named in the config, and, for training, the values the run will use, such as the precision of each enabled sweep. The gate looks up the model in the support data and checks every node:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Check
     - Stops the run when
   * - GPU architecture
     - The node's GPU is listed as unsupported for the model, or the GPU cannot be identified.
   * - ROCm version
     - The node's ROCm is below the model's minimum or above its maximum, when the model sets one.
   * - Run parameters
     - A value the run uses is unsupported on the node's GPU, for example ``precision=mxfp4`` on ``mi300x``.

The support data lists only what is unsupported, so anything not listed is allowed, including GPUs added later. It is shipped in ``cvs/lib/support_matrix/training_support_matrix.json`` and ``cvs/lib/support_matrix/inference_support_matrix.json``. The file format and how to change it are described in ``cvs/lib/support_matrix/README.md``.

A framework or model with no entry in the data runs unchecked, and the log says so:

.. code:: text

  SUPPORT-MATRIX: the framework or model under test is not available in the support matrix. This means this framework/model is not validated / characterized yet with CVS. (framework=..., model=...)

How the gate reads the nodes
============================

The gate runs its commands through the suite's connection to the launched container, on every node of the run:

- GPU architecture: ``rocm-smi --showproductname``, ``rocm-smi -a``, ``amd-smi static --asic`` and ``amd-smi list``.
- ROCm version: ``/opt/rocm/.info/version``, else ``amd-smi version --json``, else ``hipconfig --version``.

These commands do not use ``sudo``. They run as the container's user and need:

- ``rocm-smi`` or ``amd-smi`` in the container image;
- the GPU devices (``/dev/kfd`` and ``/dev/dri``) passed into the container, as the shipped configs do;
- for that user, permission to read the GPUs through those devices.

Each command has a 30-second timeout. Their output is not printed; the log shows only the parsed result, one entry per node:

.. code:: text

  SUPPORT-MATRIX: framework=jaxmaxtext model=llama3.1-405b detected={'10.0.0.11': {'arch': 'mi325x', 'rocm': '10.3.0'}, '10.0.0.12': {'arch': 'mi325x', 'rocm': '10.3.0'}}
  SUPPORT-MATRIX: PASS - jaxmaxtext/llama3.1-405b supported on the detected platform

When a node cannot be read
==========================

The gate does not guess a GPU it cannot identify:

- **GPU not identified:** when neither ``rocm-smi`` nor ``amd-smi`` names a GPU the gate recognizes, for example because the tools are missing, the devices are not visible, or the GPU is a model CVS does not know, that node is a violation. With the gate on, the run stops.
- **ROCm version not read:** the gate logs a warning and skips the ROCm range check for that node. This matters only for models that set a minimum or maximum ROCm version.
- **Support data not loaded:** with the gate on, the stage fails; with it off, the gate logs a warning and the run continues.

Turn the gate off
=================

The gate is on by default. Set ``CVS_SUPPORT_MATRIX_GATE`` to turn it off, for example to try a combination the data flags on hardware that is not yet characterized:

.. code:: bash

  CVS_SUPPORT_MATRIX_GATE=OFF cvs run jaxmaxtext_single \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/jaxmaxtext_single.json

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Value (any case)
     - Behavior
   * - Unset, or any value not listed below
     - **On.** A violation fails the stage and stops the run.
   * - ``0``, ``off``, ``false``, ``no``, ``disable``, ``disabled``
     - **Off.** Each violation is logged as a warning and the run continues.

With the gate off, the log still lists every violation, followed by:

.. code:: text

  NOTE: CVS_SUPPORT_MATRIX_GATE is disabled - continuing despite the violation(s) above.

``CVS_SUPPORT_MATRIX_GATE`` is separate from ``CVS_SUITE_GATE``. ``CVS_SUITE_GATE`` controls the suite's platform and scheduler status check that ``cvs run`` makes before the suite starts; see :doc:`/reference/cli/cvs-run`.

Read a gate failure
===================

When the gate stops a run:

- The log has one line per violation, for example:

  .. code:: text

    SUPPORT-MATRIX: UNSUPPORTED - 10.0.0.11: precision=mxfp4 is not supported on mi325x

  Other violations read ``GPU arch <arch> is not supported for this model``, ``ROCm <version> is below the required minimum <version>`` or ``is above the supported maximum <version>``, and ``could not detect a supported GPU arch (rocm-smi/amd-smi returned no recognizable device)``.
- In the suite's pytest report, ``test_support_matrix_gate`` is failed with the message ``support matrix gate blocked this run:`` followed by the violations.
- Every later workload stage is skipped with ``a prior lifecycle stage failed``. ``test_teardown`` still runs and removes the container.
- ``cvs run`` exits with a non-zero status.
- No Run Deck is written for the run, because no workload stage produced results. The log says ``Skipping Run Deck generation: no results in session store``.

To proceed, run the model on a supported GPU or ROCm release, change the run so it no longer uses the unsupported value (for example, disable the MXFP4 sweep), or turn the gate off as above.
