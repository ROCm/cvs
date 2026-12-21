"""rocblas-bench discovery and sparse-checkout clients-only build helpers.

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

import shlex

from cvs.lib.utils.placeholders import is_placeholder

DEFAULT_REPO_URL = "https://github.com/ROCm/rocm-libraries"
DEFAULT_GIT_REF = "rocm-7.2.4"
DEFAULT_BUILD_ROOT = "/tmp/cvs_rocblas_bench"

# Sparse-checkout paths needed to compile rocblas-bench against system librocblas.so
# while excluding Tensile/Logic (~1 GB of kernel YAML files).
SPARSE_CHECKOUT_PATTERNS = (
    "/projects/rocblas/clients/",
    "/projects/rocblas/cmake/",
    "/projects/rocblas/CMakeLists.txt",
    "/projects/rocblas/library/include/",
    "/projects/rocblas/library/src/include/",
    "/projects/rocblas/library/src/blas1/",
    "/projects/rocblas/library/src/blas2/",
    "/projects/rocblas/library/src/blas3/",
    "!/projects/rocblas/library/src/blas3/Tensile/",
    "/projects/rocblas/library/src/blas_ex/",
    "/projects/rocblas/library/src/src64/",
)


def is_autodetect(value):
    """True when a path/ref field is empty or a placeholder requesting auto-detection."""
    return not value or is_placeholder(str(value))


def detect_rocm_path(orch, configured_path=""):
    """Detect the active ROCm installation path on the cluster nodes."""
    if not is_autodetect(configured_path):
        return configured_path

    out_dict = orch.exec("bash -c 'ls -d /opt/rocm/core-* 2>/dev/null | sort -V | tail -1'")
    for output in out_dict.values():
        candidate = (output or "").strip()
        if candidate.startswith("/opt/rocm/core-"):
            return candidate
    return "/opt/rocm"


def detect_rocblas_bench(orch, configured_path="", rocm_path="/opt/rocm", build_root=DEFAULT_BUILD_ROOT):
    """Locate an existing rocblas-bench binary on each node, returning ``{node: path_or_None}``."""
    candidates = []
    if not is_autodetect(configured_path):
        candidates.append(configured_path)
    candidates.extend(
        [
            f"{rocm_path}/bin/rocblas-bench",
            "/opt/rocm/bin/rocblas-bench",
            f"{build_root}/build/staging/rocblas-bench",
        ]
    )

    quoted = " ".join(shlex.quote(path) for path in candidates)
    cmd = f"bash -c 'for p in {quoted}; do [ -x \"$p\" ] && echo \"$p\" && exit 0; done; command -v rocblas-bench 2>/dev/null || true'"
    out_dict = orch.exec(cmd, timeout=30)
    return {node: ((out or "").strip() or None) for node, out in out_dict.items()}


def build_install_command(
    rocm_path,
    build_root=DEFAULT_BUILD_ROOT,
    repo_url=DEFAULT_REPO_URL,
    git_ref=DEFAULT_GIT_REF,
):
    """Return a bash command that sparse-checkouts rocBLAS clients and builds rocblas-bench."""
    root = shlex.quote(build_root)
    rocm = shlex.quote(rocm_path)
    url = shlex.quote(repo_url)
    ref = shlex.quote(git_ref)
    patterns = " ".join(shlex.quote(p) for p in SPARSE_CHECKOUT_PATTERNS)

    script = (
        "set -euo pipefail\n"
        f"BUILD_ROOT={root}\n"
        f"ROCM_PATH={rocm}\n"
        'SRC_DIR="$BUILD_ROOT/src"\n'
        'BUILD_DIR="$BUILD_ROOT/build"\n'
        'BENCH_BIN="$BUILD_DIR/staging/rocblas-bench"\n'
        'if [ -x "$BENCH_BIN" ]; then echo "$BENCH_BIN"; exit 0; fi\n'
        'mkdir -p "$BUILD_ROOT"\n'
        'if [ ! -d "$SRC_DIR/.git" ]; then\n'
        f'  git clone --filter=blob:none --no-checkout --depth=1 --branch {ref} {url} "$SRC_DIR"\n'
        f'  git -C "$SRC_DIR" sparse-checkout set --no-cone {patterns}\n'
        '  git -C "$SRC_DIR" checkout\n'
        "fi\n"
        'CMAKE_BIN="$(command -v cmake || true)"\n'
        'NEED_VENV_CMAKE=1\n'
        'if [ -n "$CMAKE_BIN" ]; then\n'
        '  CMAKE_VER="$("$CMAKE_BIN" --version | head -n 1 | awk \'{print $3}\')"\n'
        '  if [ "$(printf "%s\\n3.24.4\\n" "$CMAKE_VER" | sort -V | head -n 1)" = "3.24.4" ]; then\n'
        "    NEED_VENV_CMAKE=0\n"
        "  fi\n"
        "fi\n"
        'if [ "$NEED_VENV_CMAKE" -eq 1 ]; then\n'
        '  if [ ! -x "$BUILD_ROOT/venv/bin/cmake" ]; then\n'
        '    python3 -m venv "$BUILD_ROOT/venv"\n'
        '    "$BUILD_ROOT/venv/bin/pip" install -q cmake\n'
        "  fi\n"
        '  CMAKE_BIN="$BUILD_ROOT/venv/bin/cmake"\n'
        "fi\n"
        'ARCH="$("$ROCM_PATH/bin/offload-arch" | head -n 1)"\n'
        'BLAS_LIB="$ROCM_PATH/lib/host-math/lib/librocm-openblas.so"\n'
        'BLAS_ARG=""\n'
        'if [ -f "$BLAS_LIB" ]; then BLAS_ARG="-DBLAS_LIBRARIES=$BLAS_LIB"; fi\n'
        'GEN_ARGS=""\n'
        'if command -v ninja >/dev/null 2>&1; then GEN_ARGS="-G Ninja"; fi\n'
        '"$CMAKE_BIN" $GEN_ARGS '
        '-S "$SRC_DIR/projects/rocblas/clients" '
        '-B "$BUILD_DIR" '
        "-DCMAKE_BUILD_TYPE=Release "
        '-DCMAKE_MODULE_PATH="$ROCM_PATH/share/rocmcmakebuildtools/cmake" '
        '-DCMAKE_PROJECT_INCLUDE="$ROCM_PATH/share/rocmcmakebuildtools/cmake/ROCMInstallTargets.cmake" '
        "-DBUILD_CLIENTS_BENCHMARKS=ON "
        "-DBUILD_CLIENTS_TESTS=OFF "
        "-DBUILD_CLIENTS_SAMPLES=OFF "
        "-DBUILD_FORTRAN_CLIENTS=OFF "
        "-DLINK_BLIS=OFF "
        "$BLAS_ARG "
        '-DGPU_TARGETS="$ARCH" '
        '-DCMAKE_PREFIX_PATH="$ROCM_PATH" '
        '-DROCM_PATH="$ROCM_PATH" '
        '-DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" '
        '-DCMAKE_C_COMPILER="$ROCM_PATH/bin/amdclang" '
        '-DCMAKE_CXX_FLAGS="-I$ROCM_PATH/include/rocblas -I$ROCM_PATH/include/rocblas/internal"\n'
        '"$CMAKE_BIN" --build "$BUILD_DIR" --target rocblas-bench -j"$(nproc)"\n'
        'echo "$BENCH_BIN"\n'
    )
    return f"bash -c {shlex.quote(script)}"
