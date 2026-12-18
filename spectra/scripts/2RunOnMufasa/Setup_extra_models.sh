#!/bin/bash
# Extra reconstruction models (code clones + weights + ADDITIVE packages):
#
#   bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh learned   GeoMVSNet + MVSFormer++  -> .venv-colmap (+ einops)
#   bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh must3r    MUSt3R                   -> .venv (no new package)
#   bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh cut3r     CUT3R                    -> .venv (+ transformers accelerate omegaconf)
#   bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh fast3r    Fast3R                   -> .venv (+ omegaconf lightning-utilities)
#   bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh moge3     MoGe-3                   -> .venv-pi3 (+ moge and its deps)
#   bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh all
#
# Packages are installed with `uv pip install -c <freeze of the env>`: every
# package already in the environment is pinned, so nothing is upgraded or
# removed (checked with --dry-run, 2026-11-23). They are NOT in pyproject/uv.lock:
# a later `uv sync` of that environment (Setup_env.sh) removes them -> run this
# script again afterwards. Run it from a node with internet (login node is fine:
# nothing is compiled here). Weights go to checkpoints/ (and the HF cache).
#
# Licences: GeoMVSNet, MVSFormer++ Apache-2.0; MoGe-3 MIT; MUSt3R NAVER
# non-commercial; CUT3R CC BY-NC-SA 4.0; Fast3R FAIR non-commercial.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # repo root (this script lives in spectra/scripts/2RunOnMufasa/)
REPO="$(pwd)"
export PATH="${HOME}/.local/bin:${PATH}" UV_CACHE_DIR="${HOME}/.cache/uv" HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
mkdir -p third_party checkpoints

clone() {   # url dir commit [--recursive]
    local url="$1" dir="third_party/$2" commit="$3"
    if [ ! -d "${dir}/.git" ]; then git clone ${4:-} "${url}" "${dir}"; fi
    git -C "${dir}" fetch -q origin "${commit}" 2>/dev/null || true
    git -C "${dir}" checkout -q "${commit}"
    [ "${4:-}" = "--recursive" ] && git -C "${dir}" submodule update --init --recursive
    echo "[clone] ${dir} @ $(git -C "${dir}" rev-parse --short HEAD)"
}

add_pkgs() {   # venv pkgs...
    local venv="$1"; shift
    local cons; cons="$(mktemp "${HOME}/.cache/tmp/constraints-XXXX.txt")"
    uv pip freeze --python "${venv}/bin/python" | grep -v "^-e \|@ file://" > "${cons}"
    echo "[pip] ${venv}: $* (constrained by ${cons})"
    uv pip install --python "${venv}/bin/python" -c "${cons}" "$@"
}

hf_get() {   # venv repo_id [filename] [local_dir]
    "$1/bin/python" - "$2" "${3:-}" "${4:-}" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
repo, fname, local = sys.argv[1], sys.argv[2], sys.argv[3] or None
p = hf_hub_download(repo, fname, local_dir=local) if fname else snapshot_download(repo, local_dir=local)
print("[hf]", p)
PY
}

learned() {
    clone https://github.com/doublez0108/geomvsnet geomvsnet 8ee8fd2cb06989f589e201cc9d15ad3189e4c563
    clone https://github.com/maybeLx/MVSFormerPlusPlus MVSFormerPlusPlus bdd980cfbae9a863b5489e2ed973612b192d11a5
    add_pkgs .venv-colmap "einops>=0.8"
    local g=checkpoints/geomvsnet/model_geomvsnet_release.ckpt
    mkdir -p "$(dirname "${g}")"
    if [ ! -s "${g}" ]; then
        if [ -s "${HOME}/.cache/tmp/research/weights/geomvsnet/model_geomvsnet_release.ckpt" ]; then
            cp "${HOME}/.cache/tmp/research/weights/geomvsnet/model_geomvsnet_release.ckpt" "${g}"
        else
            curl -L -o "${g}" "https://drive.usercontent.google.com/download?id=147_UbjE87E-HB9sZ5yLDbckynH825nJd&export=download&confirm=t"
        fi
    fi
    ls -la "${g}"
    local m=checkpoints/mvsformerpp/tnt_ckpt/model_best.pth
    if [ ! -s "${m}" ]; then
        echo "[mvsformerpp] MANUAL STEP: the weights need a OneDrive login."
        echo "  Open https://1drv.ms/f/s!AnZvbwfkzTydkk0TEvkA7M8cRY92?e=ZjncP5 , download tnt_ckpt/"
        echo "  (model_best.pth + config.json) and copy it to ${REPO}/checkpoints/mvsformerpp/tnt_ckpt/"
    fi
}

must3r() {
    clone https://github.com/naver/must3r must3r efc5b08fbbaba814706880932ba2497472096925 --recursive
    local c=checkpoints/must3r/MUSt3R_512.pth
    mkdir -p "$(dirname "${c}")"
    [ -s "${c}" ] || curl -L -o "${c}" https://download.europe.naverlabs.com/ComputerVision/MUSt3R/MUSt3R_512.pth
    ls -la "${c}"
}

cut3r() {
    clone https://github.com/CUT3R/CUT3R CUT3R 8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf
    add_pkgs .venv transformers accelerate omegaconf
    local c=checkpoints/cut3r/cut3r_512_dpt_4_64.pth
    mkdir -p "$(dirname "${c}")"
    if [ ! -s "${c}" ]; then
        hf_get .venv liguang0115/cut3r cut3r_512_dpt_4_64.pth checkpoints/cut3r \
            || hf_get .venv blanchon/CUT3R cut3r_512_dpt_4_64.pth checkpoints/cut3r
    fi
    ls -la "${c}"
}

fast3r() {
    clone https://github.com/facebookresearch/fast3r fast3r 33104d4b5b8df43795ecded236194958bbdac572
    add_pkgs .venv omegaconf lightning-utilities
    [ -s checkpoints/fast3r/Fast3R_ViT_Large_512/model.safetensors ] \
        || hf_get .venv jedyang97/Fast3R_ViT_Large_512 "" checkpoints/fast3r/Fast3R_ViT_Large_512
    ls -la checkpoints/fast3r/Fast3R_ViT_Large_512
}

moge3() {
    add_pkgs .venv-pi3 "moge @ git+https://github.com/microsoft/MoGe@74fbce054ebed49800de42d0ad0e83495065719a"
    hf_get .venv-pi3 Ruicheng/moge-3-vitl model.pt      # into the HF cache (jobs run HF_HUB_OFFLINE=1)
}

case "${1:-all}" in
    learned) learned ;; must3r) must3r ;; cut3r) cut3r ;; fast3r) fast3r ;; moge3) moge3 ;;
    all) learned; must3r; cut3r; fast3r; moge3 ;;
    *) echo "usage: bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh learned|must3r|cut3r|fast3r|moge3|all"; exit 1 ;;
esac
echo "Done."
