# PyTorch Training (LLM) image

The PyTorch Training workloads use one image, built on `rocm/primus:v26.3` so they share the ROCm
and PyTorch stack of the Megatron and TorchTitan suites. Build it from the repository root:

```bash
docker build \
  -f build_tools/pytorch_training/Dockerfile.primus-26.3 \
  -t cvs/pytorch-training:primus26.3-torch2.10-hf4.57 \
  .
```

Primus already carries PyTorch 2.10, torchao (FP8 training) and flash-attn for ROCm. The
Dockerfile adds:

- Transformers 4.57.1, for the DeepSeek-V2 and GPT-OSS model classes
- Accelerate 1.10.1 and Datasets 4.0.0
- CodeCarbon 3.2.4, the same commit as the PyTorch Vision images
- lm-evaluation-harness 0.4.9.2, for the benchmark scores

The versions are build arguments, so a different pin can be passed with `--build-arg`. The build
imports every model class the shipped configs use and asserts the CodeCarbon version, so a wrong
pin fails the build.

Build the image on the GPU nodes that will run the suite, or copy it there.
A matching tag does not show that the node ran the new build: CVS can reuse an older image that
carries the same tag. Before the smoke, compare the image ID on every target with the builder's:

```bash
docker image inspect -f '{{.Id}}' cvs/pytorch-training:primus26.3-torch2.10-hf4.57
```

## Verify the image

A smoke config exercises the image end to end: it checks the GPUs and that the image can import
every Python module the workload needs, tokenizes the corpus, then trains and round-trips a
checkpoint. The tag above is the one the shipped configs use.

1. Lay out the models and the WikiText-103 corpus as described in
   `docs/how-to/test-suites/training/pytorch_training.rst`.
2. Copy the shipped smoke config and its threshold file, replace every `<changeme...>`,
   and create the log directory.
3. Run the suite, passing the paths of your prepared copies (the shipped templates under
   `cvs/input/` still contain placeholders):

   ```bash
   cvs run pytorch_training_single \
     --cluster_file <path/to/your/cluster.json> \
     --config_file <path/to/your/pytorch_training_smoke_config.json> \
     -vvv -s
   ```

   To check only the image first, name the stages that start and remove the container along
   with the check, using the same `--cluster_file` and `--config_file` flags as above:
   `cvs run pytorch_training_single test_launch_container test_verify_environment test_teardown`.

The image is good when the full smoke suite (step 3, without stage names) exits zero. Passing
`test_verify_environment` is a diagnostic only: a run can pass it while another check, such as
the checkpoint state match, fails. The image is not built in CI, so repeat the check after every
rebuild.
