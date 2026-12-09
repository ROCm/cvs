# PyTorch Vision images

The PyTorch Vision workloads use three images. Each builds on the previous one, so all of them
run the same ROCm and PyTorch stack. Build them in this order, from the repository root:

```bash
docker build \
  -f build_tools/pytorch_vision/Dockerfile.rocal-7.2.4 \
  -t cvs/pytorch-rocal:rocm7.2.4-py3.12-torch2.10-rocal2.5.0 \
  .
docker build \
  -f build_tools/pytorch_vision/Dockerfile.hf-7.2.4 \
  -t cvs/pytorch-vision-hf:rocm7.2.4-py3.12-torch2.10-hf \
  .
docker build \
  -f build_tools/pytorch_vision/Dockerfile.tasks-7.2.4 \
  -t cvs/pytorch-vision-tasks:rocm7.2.4-py3.12-torch2.10-tasks \
  .
```

| Image | Adds | Workloads |
|---|---|---|
| rocAL | rocAL 2.5.0 and CodeCarbon on `rocm/pytorch` | W1, W2, W3, W7 |
| HF | Transformers 4.57.1, Accelerate 1.10.1, Datasets 4.0.0 | W6 |
| tasks | timm, pycocotools, scipy, einops and the Vision Mamba kernels | W4, W5, W8, W9, W10, W11 |

The HF and tasks images name their base with a build argument (`ROCAL_IMAGE`, `HF_IMAGE`), so a
renamed base can be passed with `--build-arg`. The tasks image compiles the Mamba kernels for
`PYTORCH_ROCM_ARCH` (default `gfx942`) with `MAX_JOBS` parallel jobs (default 64); lower
`MAX_JOBS` if the build runs out of memory. Each Dockerfile asserts the versions
it installs, so a wrong pin fails the build.

Build the images on the GPU nodes that will run the suite, or copy them there.
A matching tag does not show that the node ran the new build: CVS can reuse an older image that
carries the same tag. Before the smoke, compare the image ID on every target with the builder's:

```bash
docker image inspect -f '{{.Id}}' cvs/pytorch-rocal:rocm7.2.4-py3.12-torch2.10-rocal2.5.0
```

The rocAL Dockerfile pins:

- ROCm 7.2.4
- Python 3.12
- PyTorch 2.10
- torchvision 0.25
- rocAL 2.5.0

The AMD graphics repository is required because rocAL's rocDecode/rocJPEG
dependencies require `mesa-amdgpu-va-drivers`, which is not in the base
PyTorch image's ROCm-only apt source.

## Verify the image

A smoke config exercises its image end to end: it checks the GPUs and that the image can import
every Python module the workload needs, then trains. The tags above are the ones the shipped
configs use.

1. Prepare the workload's dataset as described in
   `docs/how-to/test-suites/training/pytorch_vision.rst`. For an ImageNet root
   (`train/<label>/*.JPEG`, `val/<label>/*.JPEG`), run `sanitize_imagefolder.py` on it first.
2. Copy the shipped smoke config and its threshold file, replace every `<changeme...>`,
   and create the log directory.
3. Run the suite, passing the paths of your prepared copies (the shipped templates under
   `cvs/input/` still contain placeholders):

   ```bash
   cvs run pytorch_vision_single \
     --cluster_file <path/to/your/cluster.json> \
     --config_file <path/to/your/pytorch_vision_smoke_config.json> \
     -vvv -s
   ```

   To check only the image first, name the stages that start and remove the container along
   with the check, using the same `--cluster_file` and `--config_file` flags as above:
   `cvs run pytorch_vision_single test_launch_container test_verify_environment test_teardown`.
   `test_verify_environment` alone does not start a container. These stages check the GPUs and
   the Python modules without training; rocAL decoding itself is exercised by
   `test_real_data_smoke[...]`.

The image is good when the full smoke suite (step 3, without stage names) exits zero. Passing
`test_verify_environment` and `test_real_data_smoke[...]` is a diagnostic only: a run can pass both
while another check, such as the checkpoint-loss bound, fails. These images are not built in CI, so
repeat the check after every rebuild.
