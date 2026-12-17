#!/bin/bash
# External MVS programs for vision.backend: acmm | acmmp | openmvs
# (spectra/vision/backends/external_mvs.py). The Python side of these back-ends
# runs in .venv-colmap (bash spectra/scripts/2RunOnMufasa/Setup_env.sh colmap); this script installs only the
# programs, outside uv:
#
#   bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh deps      micromamba (~/.local/bin) + conda-forge env .mamba-mvs
#                               (OpenCV C++, Eigen; OpenMVS with CUDA)
#   bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh acmm      clone + build third_party/ACMM/build/ACMM
#   bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh acmmp     clone + build third_party/ACMMP/build/ACMMP
#   bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh openmvs   OpenMVS programs in .mamba-mvs/bin (from deps)
#   bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh all       everything
#
# ACMM / ACMMP (MIT) are CUDA programs from 2019-2022: their CMakeLists are
# patched for this cluster (A100 = sm_80, CUDA 13 drops < sm_75, C++17, no
# -march=native so a binary built on one node runs on the others) and linked to
# OpenCV from .mamba-mvs (rpath). Build on a GPU node (nvcc needs more memory
# than the login node allows), e.g. inside an sbatch / srun job.
# OpenMVS is AGPL-3.0 (only matters if redistributed).
set -euo pipefail
cd "$(dirname "$0")/../../.."   # repo root (this script lives in spectra/scripts/2RunOnMufasa/)
REPO="$(pwd)"
ENV="${REPO}/.mamba-mvs"
MAMBA="${HOME}/.local/bin/micromamba"
export MAMBA_ROOT_PREFIX="${HOME}/.cache/micromamba"
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}"
ARCH="${CUDA_ARCH:-80}"

deps() {
    if [ ! -x "${MAMBA}" ]; then
        echo "[deps] micromamba -> ${MAMBA}"
        mkdir -p "${HOME}/.local/bin"
        curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "${HOME}/.local" bin/micromamba
    fi
    if [ ! -d "${ENV}" ]; then
        echo "[deps] conda-forge env ${ENV}: opencv eigen openmvs"
        # OpenMVS: prefer a CUDA build (falls back to the CPU one if none solves)
        "${MAMBA}" create -y -p "${ENV}" -c conda-forge "opencv>=4" eigen "openmvs=*=*cuda*" \
            || "${MAMBA}" create -y -p "${ENV}" -c conda-forge "opencv>=4" eigen openmvs
    fi
    "${MAMBA}" list -p "${ENV}" | grep -E "^(opencv|libopencv|openmvs|eigen) " || true
}

build_acm() {   # $1 = ACMM | ACMMP
    local name="$1" dir="${REPO}/third_party/$1"
    [ -d "${ENV}" ] || deps
    mkdir -p "${REPO}/third_party"
    [ -d "${dir}" ] || git clone --depth 1 "https://github.com/GhiXu/${name}.git" "${dir}"
    local cm="${dir}/CMakeLists.txt"
    [ -f "${cm}.orig" ] || cp "${cm}" "${cm}.orig"
    cp "${cm}.orig" "${cm}"
    sed -i \
        -e '/set(CUDA_TOOLKIT_ROOT_DIR/d' \
        -e 's/cmake_minimum_required *(VERSION 2.8)/cmake_minimum_required (VERSION 3.10)/' \
        -e "s/-gencode arch=compute_[0-9]*,code=sm_[0-9]*//g" \
        -e "s/--compiler-options -Wall/--compiler-options -Wall -gencode arch=compute_${ARCH},code=sm_${ARCH}/" \
        -e 's/-std=c++11/-std=c++17/g' \
        -e 's/ -march=native//' \
        "${cm}"
    grep -n "gencode\|std=c\|march" "${cm}"
    echo "[${name}] build (CUDA ${CUDA_HOME}, sm_${ARCH}, OpenCV ${ENV})"
    cmake -S "${dir}" -B "${dir}/build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POLICY_DEFAULT_CMP0146=OLD \
        -DCUDA_TOOLKIT_ROOT_DIR="${CUDA_HOME}" \
        -DOpenCV_DIR="${ENV}/lib/cmake/opencv4" \
        -DCMAKE_PREFIX_PATH="${ENV}" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,${ENV}/lib" \
        -DCMAKE_BUILD_RPATH="${ENV}/lib"
    cmake --build "${dir}/build" -j "${SLURM_CPUS_PER_TASK:-4}"
    ls -la "${dir}/build/${name}"
    "${dir}/build/${name}" 2>&1 | head -2 || true     # prints USAGE
}

openmvs() {
    [ -d "${ENV}" ] || deps
    for t in InterfaceCOLMAP DensifyPointCloud; do
        p="$(ls "${ENV}/bin/${t}" "${ENV}/bin/OpenMVS/${t}" 2>/dev/null | head -1 || true)"
        [ -n "${p}" ] || { echo "[openmvs] ${t} not in ${ENV}/bin: check the openmvs package"; exit 1; }
        echo "[openmvs] ${p}"
        LD_LIBRARY_PATH="${ENV}/lib:${LD_LIBRARY_PATH:-}" "${p}" --help 2>&1 | head -3 || true
    done
}

case "${1:-all}" in
    deps) deps ;;
    acmm) build_acm ACMM ;;
    acmmp) build_acm ACMMP ;;
    openmvs) openmvs ;;
    all) deps; build_acm ACMM; build_acm ACMMP; openmvs ;;
    *) echo "usage: bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh deps|acmm|acmmp|openmvs|all"; exit 1 ;;
esac
echo "Done. Use vision.backend: acmm | acmmp | openmvs (environment .venv-colmap)."
