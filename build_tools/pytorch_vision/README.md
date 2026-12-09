# PyTorch Vision rocAL image

Build the rocAL 2.5.0 image matched to ROCm 7.2.4:

```bash
docker build \
  -f build_tools/pytorch_vision/Dockerfile.rocal-7.2.4 \
  -t cvs/pytorch-rocal:rocm7.2.4-py3.12-torch2.10-rocal2.5.0 \
  .
```

Build the image on the GPU node that will run the suite, or copy the rebuilt image there.
A matching tag does not show that the node ran the new build: CVS can reuse an older image that
carries the same tag. Before the smoke, compare the image ID on the target with the builder's:

```bash
docker image inspect -f '{{.Id}}' cvs/pytorch-rocal:rocm7.2.4-py3.12-torch2.10-rocal2.5.0
```

The Dockerfile pins:

- ROCm 7.2.4
- Python 3.12
- PyTorch 2.10
- torchvision 0.25
- rocAL 2.5.0

The AMD graphics repository is required because rocAL's rocDecode/rocJPEG
dependencies require `mesa-amdgpu-va-drivers`, which is not in the base
PyTorch image's ROCm-only apt source.

## Verify the image

The smoke profile exercises the image end to end: it checks torch, torchvision, GPU count
and architecture, then trains on GPU-decoded rocAL ImageNet batches. The image tag above is the
one the shipped config uses.

1. Prepare an ImageNet root (`train/<label>/*.JPEG`, `val/<label>/*.JPEG`) and run
   `sanitize_imagefolder.py` on it, as described in
   `docs/how-to/test-suites/training/pytorch_vision.rst`.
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
   `test_verify_environment` alone does not start a container. These stages check torch,
   torchvision and the GPUs without training; rocAL itself is exercised by
   `test_real_data_smoke[...]`.

The image is good when the full smoke suite (step 3, without stage names) exits zero. Passing
`test_verify_environment` and `test_real_data_smoke[...]` is a diagnostic only: a run can pass both
while another check, such as the checkpoint-loss bound, fails. This image is not built in CI, so
repeat the check after every rebuild.
