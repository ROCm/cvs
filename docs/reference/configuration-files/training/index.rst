.. meta::
  :description: Index of CVS training test configuration schemas, covering JAX MaxText, Megatron, TorchTitan, and Aorta distributed training, and PyTorch Vision single-node and multi-node training benchmark suites.
  :keywords: CVS, training, JAX, MaxText, Megatron, TorchTitan, Aorta, PyTorch Vision, ROCm, GPU, AMD, distributed, benchmark, JSON

******************************************************************
Cluster Validation Suite (CVS) training test configuration schemas
******************************************************************

JSON configuration schemas for distributed training benchmarks under |cvs-input-config-file-training|_.

- :doc:`JAX MaxText </reference/configuration-files/training/jaxmaxtext>` — MaxText pre-training (single-node and distributed)
- :doc:`Megatron </reference/configuration-files/training/megatron>` — Llama and DeepSeek, single-node and distributed
- :doc:`PyTorch Training (LLM) </reference/configuration-files/training/pytorch_training>` — FSDP2 LLM pre-training and fine-tuning (single-node and distributed)
- :doc:`PyTorch Vision </reference/configuration-files/training/pytorch_vision>` — classification, detection, segmentation and vision-language training (single-node and multi-node)
- :doc:`TorchTitan </reference/configuration-files/training/torchtitan>` — TorchTitan pre-training (single-node and distributed)
- :doc:`Aorta (Distributed Training) </reference/configuration-files/training/aorta>` — Aorta RCCL/training throughput benchmark

See :doc:`/how-to/test-suites/training/index` for more information on running these tests.


.. |cvs-input-config-file-training| replace:: ``cvs/input/config_file/training/``
.. _cvs-input-config-file-training: https://github.com/ROCm/cvs/tree/release/cvs-0.4.0/cvs/input/config_file/training/
