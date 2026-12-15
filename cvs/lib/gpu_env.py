"""GPU-visibility environment shared by suites that launch GPU ranks under a scheduler."""

GPU_VISIBILITY_ENV_VARS = ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')
UNSET_GPU_VISIBILITY = 'unset ' + ' '.join(GPU_VISIBILITY_ENV_VARS)
