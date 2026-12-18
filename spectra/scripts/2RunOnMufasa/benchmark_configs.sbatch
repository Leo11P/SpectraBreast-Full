#!/bin/bash
#SBATCH --job-name=spectra_cfg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=jobs
#SBATCH --qos=gpuwide
#SBATCH --gres=gpu:4g.20gb:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/lpassoni/SpectraBreast-Full/logs/benchmark_cfg-%j.out
#SBATCH --error=/home/lpassoni/SpectraBreast-Full/logs/benchmark_cfg-%j.out

# Benchmark of CONFIGURATIONS (follow-up of spectra/scripts/2RunOnMufasa/benchmark_backends.sbatch,
# job 6510, RESULTS/20-11-2026): every named configuration below x every sample
# runs `spectra full` with stages [vision, validation]; then the official
# summary and the phantom-only precision / recall / F (logs/phantom_only_stats.py,
# on this date + the 6510 baseline).
#
#   RUNS="colmap_clahe colmap_pm9" sbatch spectra/scripts/2RunOnMufasa/benchmark_configs.sbatch
#   RUNS=@colmap  -> every colmap_* configuration (1.A / 1.B / 1.C)
#   RUNS=@cond    -> every new conditioning + mast3r sub2 (2.)
#   RUNS=@mvs     -> ACMM / ACMMP / OpenMVS (3., after spectra/scripts/2RunOnMufasa/setup_mvs.sbatch)
#   RUNS=@new     -> GeoMVSNet, MVSFormer++, MUSt3R, CUT3R, Fast3R, MoGe-3 (after Setup_extra_models.sh)
#   SAMPLES="T1_P1_R2" RUNS=... sbatch ...      a subset
#
# Estimated time per configuration on 5 samples (from 6510): colmap ~1h40,
# pi3 ~2h, da3 ~2h30, mapanything ~7h30 (!), dust3r ~1h15, pow3r ~1h10,
# mast3r sub2 ~2h+. @colmap ~10h, @cond ~20h: submit them as two jobs.
# The colmap_*vggtfill runs read RESULTS/20-11-2026/<sample>/vggt_omega-512/vision.
set -uo pipefail
cd ~/SpectraBreast-Full
export PYTHONUNBUFFERED=1   # live progress in the per-run logs
export PATH="${HOME}/.local/bin:${PATH}"
export UV_CACHE_DIR="${HOME}/.cache/uv" PIP_CACHE_DIR="${HOME}/.cache/pip" \
       HF_HOME="${HOME}/.cache/huggingface" TORCH_HOME="${HOME}/.cache/torch" \
       TMPDIR="${HOME}/.cache/tmp" HF_HUB_OFFLINE=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${TMPDIR}"

VGGT_PRIOR='RESULTS/20-11-2026/{sample}/vggt_omega-512/vision'
PM9='vision.colmap.patch_match_window_radius=9 vision.colmap.patch_match_window_step=2'
LOOSE='vision.colmap.filter_min_ncc=0.05 vision.colmap.filter_min_triangulation_angle=1.5'

# name -> "backend|--set overrides (space separated, no spaces inside a value)"
declare -A CATALOG=(
    # 1.A contrast, 1.B PatchMatch, 1.C COLMAP + VGGT hole filling (conditioning k)
    [colmap_clahe]="colmap|vision.colmap.conditioning=k vision.colmap.contrast=clahe vision.run_tag=clahe"
    [colmap_pm9]="colmap|vision.colmap.conditioning=k ${PM9} vision.run_tag=pm9"
    [colmap_pm9loose]="colmap|vision.colmap.conditioning=k ${PM9} ${LOOSE} vision.run_tag=pm9loose"
    [colmap_clahe_pm9loose]="colmap|vision.colmap.conditioning=k vision.colmap.contrast=clahe ${PM9} ${LOOSE} vision.run_tag=clahe-pm9loose"
    [colmap_vggtfill]="colmap|vision.colmap.conditioning=k vision.colmap.prior_run_dir=${VGGT_PRIOR} vision.run_tag=vggtfill"
    [colmap_clahe_pm9loose_vggtfill]="colmap|vision.colmap.conditioning=k vision.colmap.contrast=clahe ${PM9} ${LOOSE} vision.colmap.prior_run_dir=${VGGT_PRIOR} vision.run_tag=clahe-pm9loose-vggtfill"
    # 2. conditioning not tested yet (+ mast3r denser SfM)
    [pi3_k]="pi3|vision.pi3.conditioning=k"
    [pi3_kpose]="pi3|vision.pi3.conditioning=kpose"
    [da3_kpose]="da3|vision.da3.conditioning=kpose"
    [dust3r_kpose]="dust3r|vision.dust3r.conditioning=kpose"
    [pow3r_kpose]="pow3r|vision.pow3r.conditioning=kpose"
    [colmap_kpose]="colmap|vision.colmap.conditioning=kpose"
    [mast3r_sub2]="mast3r|vision.mast3r.sfm_subsample=2 vision.run_tag=sub2"
    [mapanything_kpose]="mapanything|vision.mapanything.conditioning=kpose"
    # 3. external MVS on COLMAP's sparse model (needs bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh first: spectra/scripts/2RunOnMufasa/setup_mvs.sbatch)
    [acmm_k]="acmm|vision.acmm.conditioning=k"
    [acmmp_k]="acmmp|vision.acmmp.conditioning=k"
    [openmvs_k]="openmvs|vision.openmvs.conditioning=k"
    [acmmp_clahe]="acmmp|vision.acmmp.conditioning=k vision.acmmp.contrast=clahe vision.run_tag=clahe"
    # 4. new models (needs bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh first)
    [geomvsnet_k]="geomvsnet|vision.geomvsnet.conditioning=k"
    [mvsformerpp_k]="mvsformerpp|vision.mvsformerpp.conditioning=k"
    [must3r_k]="must3r|vision.must3r.conditioning=k"
    [cut3r_k]="cut3r|vision.cut3r.conditioning=k"
    [fast3r_k]="fast3r|vision.fast3r.conditioning=k"
    [moge3_kpose]="moge3|vision.moge3.conditioning=kpose"
)
GROUP_COLMAP="colmap_clahe colmap_pm9 colmap_pm9loose colmap_clahe_pm9loose colmap_vggtfill colmap_clahe_pm9loose_vggtfill"
GROUP_COND="pi3_k pi3_kpose da3_kpose dust3r_kpose pow3r_kpose colmap_kpose mast3r_sub2 mapanything_kpose"
GROUP_MVS="acmm_k acmmp_k openmvs_k acmmp_clahe"
GROUP_NEW="geomvsnet_k mvsformerpp_k must3r_k cut3r_k fast3r_k moge3_kpose"

RUNS="${RUNS:-@colmap}"
RUNS="${RUNS//@colmap/${GROUP_COLMAP}}"
RUNS="${RUNS//@cond/${GROUP_COND}}"
RUNS="${RUNS//@mvs/${GROUP_MVS}}"
RUNS="${RUNS//@new/${GROUP_NEW}}"
SAMPLES="${SAMPLES:-T1_P1_R2 T2_P1_R2 T3_P1_R2 T4_P1_R2 T5_P1_R2}"
DATE="${DATE:-$(date +%d-%m-%Y)}"
COMMON=(--date "${DATE}" --set 'stages=["vision","validation"]' --force-vision)
LOGDIR="logs/benchmark_cfg-${SLURM_JOB_ID:-local}"
mkdir -p "${LOGDIR}"

registry() {
python3 - "$@" <<'PY'
import importlib.util, sys
s = importlib.util.spec_from_file_location("spectra_registry", "spectra/vision/backends/registry.py")
m = importlib.util.module_from_spec(s); sys.modules["spectra_registry"] = m; s.loader.exec_module(m)
b = m.backend_spec(sys.argv[1])
print(b.venv, " ".join(b.uv_extras))
PY
}

echo "Node $(hostname)  job ${SLURM_JOB_ID:-local}  $(date)"
echo "runs    : ${RUNS}"
echo "samples : ${SAMPLES}"
echo "date    : ${DATE}"
echo "commit  : $(git log --oneline -1)   (+ $(git status --porcelain | wc -l) uncommitted files)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1 || true

declare -A RESULT
fail=0
for NAME in ${RUNS}; do
    echo; echo "=============== ${NAME} ==============="
    ENTRY="${CATALOG[$NAME]:-}"
    if [ -z "${ENTRY}" ]; then
        for S in ${SAMPLES}; do RESULT[$NAME,$S]="FAIL unknown"; done; fail=1; continue
    fi
    BACKEND="${ENTRY%%|*}"; SETS=()
    for kv in ${ENTRY#*|}; do SETS+=(--set "${kv}"); done
    SPEC=$(registry "${BACKEND}") || { for S in ${SAMPLES}; do RESULT[$NAME,$S]="FAIL backend"; done; fail=1; continue; }
    VENV="${SPEC%% *}"; EXTRAS="--extra processing"
    for e in ${SPEC#* }; do EXTRAS="${EXTRAS} --extra ${e}"; done
    [ -d "${VENV}" ] || { for S in ${SAMPLES}; do RESULT[$NAME,$S]="FAIL no ${VENV}"; done; fail=1; continue; }
    export UV_PROJECT_ENVIRONMENT="${VENV}"
    echo "  ${BACKEND} ${SETS[*]}"
    for S in ${SAMPLES}; do
        LOG="${LOGDIR}/${NAME}__${S}.log"
        t0=$(date +%s)
        uv run --no-sync ${EXTRAS} spectra full --sample "${S}" "${COMMON[@]}" \
            --set "vision.backend=${BACKEND}" "${SETS[@]}" > "${LOG}" 2>&1
        rc=$?
        dt=$(( $(date +%s) - t0 ))
        if [ $rc -eq 0 ]; then
            grep -q "SPECTRA FULL COMPLETED" "${LOG}" || rc=98
            [ -n "$(find "RESULTS/${DATE}/${S}" -path '*/validation/vision/metrics.json' \
                    -newermt "@${t0}" 2>/dev/null)" ] || rc=99
        fi
        if [ $rc -eq 0 ]; then
            RESULT[$NAME,$S]="OK $((dt/60))m$((dt%60))s"
        else
            RESULT[$NAME,$S]="FAIL rc=$rc $((dt/60))m"; fail=1
            echo "--- ${S}: FAILED (rc=$rc), last lines of ${LOG}:"; tail -25 "${LOG}"
        fi
        echo "  ${S}: ${RESULT[$NAME,$S]}"
    done
done

echo; echo "=============== validation summary ==============="
export UV_PROJECT_ENVIRONMENT=.venv
uv run --no-sync --extra processing spectra validate summary --modality vision || { echo "summary FAILED"; fail=1; }
echo; echo "=============== phantom-only precision / recall / F ==============="
uv run --no-sync --extra processing python logs/phantom_only_stats.py RESULTS/20-11-2026 "RESULTS/${DATE}" \
    --out RESULTS/_validation/phantom_only.json || { echo "phantom stats FAILED"; fail=1; }

echo; echo "=============== RUNS ==============="
for NAME in ${RUNS}; do
    printf "  %-32s" "${NAME}"
    for S in ${SAMPLES}; do printf " %-14s" "${RESULT[$NAME,$S]:-?}"; done; echo
done
echo "End $(date)"
exit $fail
