# SpectraBreast — Vision & Registration Pipeline

Contributors: **Alberto Rota**, **Leonardo Passoni**, **Anna Bicchi**

A two-stage pipeline for intraoperative margin assessment on breast specimens:

1. **Vision** — multi-view RGB → metric 3D surface, via MASt3R-SfM, scaled and
   aligned to a world frame using ArUco markers placed around the specimen.
2. **Registration** — an ENVI hyperspectral cube → registered onto that 3D
   surface, producing a spectral point cloud plus error/coverage diagnostics.

The two stages talk to each other through exactly two files, both written by
Vision and read by Registration:

| File | Meaning |
| --- | --- |
| `surface_mesh.ply` | reconstructed surface, metres, in the ArUco-aligned output frame |
| `aruco_markers_3d.json` | 3D marker corners in the same frame |

Registration can use the fused point cloud `cloud.ply` instead of the mesh
(`registration.source: cloud`): same homography, but each render pixel takes
the median Z of the cloud points falling in it, with no hole filling.

Everything is driven by one YAML config and one CLI (`spectra`). On the robot
PC the same CLI also calibrates the camera (`spectra calibrate`, §8) and
acquires the RGB views (`spectra acquire`); `spectra validate` (§9) checks the
reconstruction against 3D-printed phantoms.

---

## Quick start

Every setting is in **`configs/default.yaml`**: edit it (sample name, stages,
model, Mufasa on/off), then open a terminal **in the repository folder** and run

```bash
uv run spectra
```

It shows the sample, the model and where vision / registration run, then a
numbered menu (acquisition, live camera view, preview of the poses, full
pipeline, vision, registration, validation, calibration). Type the number,
confirm, and it starts the matching command, which it also prints so you can
type it directly next time:

```bash
uv run spectra acquire            # acquisition (the robot moves)
uv run spectra acquire live       # live camera view only (focus), no robot
uv run spectra acquire preview    # all the planned poses in Rerun, robot still
uv run spectra full               # the `stages:` of the YAML on the sample
uv run spectra vision             # 3D reconstruction only
uv run spectra registration       # HSI registration only
uv run spectra validate           # validation of the sample (`validate summary`: all samples)
uv run spectra calibrate          # camera calibration (`calibrate calibration acquire`, ...)
```

`uv run spectra --help` lists the commands, `uv run spectra <command> --help`
their options. All the options of §4 (`--config`, `--sample`, `--date`,
`--set`, ...) still work; `--config` defaults to `configs/default.yaml`. A
mistyped command or word prints what to type instead.

---

## Table of contents

- [Quick start](#quick-start)
- [1. Local Setup](#1-local-setup)
- [2. Mufasa Setup](#2-mufasa-setup)
- [3. Dataset layout](#3-dataset-layout)
- [4. CLI reference](#4-cli-reference)
- [5. Running locally](#5-running-locally)
- [6. Running on Mufasa (SLURM)](#6-running-on-mufasa-slurm)
- [7. Outputs](#7-outputs)
- [8. Camera calibration (robot PC)](#8-camera-calibration-robot-pc)
- [9. Validation](#9-validation)


---

## 1. Local Setup

Dependency management is `uv`. Install it first if needed:
<https://docs.astral.sh/uv/#installation>.

The 3D reconstruction model is chosen with `vision.backend` (`mast3r`,
`vggt_omega`, `pi3`, `da3`, `mapanything`, `dust3r`, `pow3r`, `colmap`). Each
model runs in **its own virtual environment** with the `processing` extra plus
the model's extra (`pyproject.toml`); `dust3r` and `pow3r` need the same
packages as `mast3r` and share its environment:

| `vision.backend` | Environment | uv extras | Model code |
| --- | --- | --- | --- |
| `mast3r` | `.venv` | `processing`, `mast3r` | clone in `mast3r/` (§1.2) |
| `vggt_omega` | `.venv-vggt_omega` | `processing`, `vggt-omega` | installed by the extra (git, pinned commit) |
| `pi3` | `.venv-pi3` | `processing`, `pi3` | idem |
| `da3` | `.venv-da3` | `processing`, `da3` | idem (Python 3.10-3.12) |
| `mapanything` | `.venv-mapanything` | `processing`, `mapanything` | idem |
| `dust3r` | `.venv` | `processing`, `mast3r` | `mast3r/dust3r` (MASt3R's submodule, §1.2) |
| `pow3r` | `.venv` | `processing`, `mast3r` | clone in `pow3r/` (§1.2) |
| `colmap` | `.venv-colmap` | `processing`, `colmap` | `pycolmap-cuda12` wheel (Linux x86_64, CUDA) |

On Mufasa `bash spectra/scripts/2RunOnMufasa/Setup_env.sh <model>` builds it (§2.2) and every job runs in the
environment of the model in its config. Locally, select it with
`UV_PROJECT_ENVIRONMENT`, e.g.
`UV_PROJECT_ENVIRONMENT=.venv-vggt_omega uv sync --extra processing --extra vggt-omega`.

MASt3R and ASMK are **not** pip dependencies — they are cloned *inside* the repo
at fixed paths. `spectra/vision/backends/mast3r_backend.py` appends
`<repo_root>/mast3r` to `sys.path` at runtime, so the location is not
configurable.

### 1.1 Clone the repo

```bash
git clone https://github.com/Leo11P/SpectraBreast-Full.git
cd SpectraBreast-Full
```

### 1.2 Clone MASt3R and ASMK into the repo

```bash
# MASt3R — --recursive is required (pulls dust3r and croco as submodules)
git clone --recursive https://github.com/naver/mast3r.git mast3r

# ASMK — must live at mast3r/asmk (Setup_env.sh and the config expect it there)
git clone https://github.com/jenicek/asmk.git mast3r/asmk

# Pow3R (only for vision.backend: pow3r) — --recursive pulls its own dust3r
git clone --recursive https://github.com/naver/pow3r.git pow3r
```

Resulting layout:

```
SpectraBreast-Full/
  mast3r/
    dust3r/          <- also the code of vision.backend: dust3r
      croco/
    asmk/
  pow3r/             <- vision.backend: pow3r
    dust3r/
    checkpoints/Pow3R_ViTLarge_BaseDecoder_512_linear.pth
  spectra/
  configs/
```

`mast3r/`, `asmk/` and `pow3r/` are in `.gitignore` and are never committed.

### 1.3 Create the environment

```bash
uv sync --extra processing --extra mast3r          # core + vision/registration deps + torch (cu130 index) + MASt3R's packages
uv run pip install -r mast3r/requirements.txt
uv run pip install -r mast3r/dust3r/requirements.txt
```

The `processing` extra (torch, open3d, trimesh, ...) is what vision and
registration need whatever the model; the core alone is the light robot-PC
install (§1.7). A plain `uv sync` removes the extras again: always pass them.

VGGT-Omega (`vision.backend: vggt_omega`), in its own environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-vggt_omega uv sync --extra processing --extra vggt-omega
```

The other models the same way (`--extra pi3`, `--extra da3`, `--extra mapanything`,
`--extra colmap`, each in its `.venv-<model>`; `dust3r` and `pow3r` use this
`.venv`). Some of their pins would break this environment;
`pyproject.toml` (`[tool.uv] override-dependencies`) keeps numpy 2, never installs
`opencv-python` / `opencv-python-headless` (they clash with
`opencv-contrib-python`, `cv2.aruco`) nor `xformers` (optional in DA3), and keeps
`rerun-sdk>=0.30` (MapAnything pins 0.24). `torchaudio` (pulled by MapAnything)
comes from the same PyTorch index as torch.

### 1.4 Build and install ASMK

ASMK ships a Cython extension that must be compiled before install:

```bash
uv run pip install cython
cd mast3r/asmk/cython && uv run cythonize *.pyx && cd ../../..
uv run pip install -e mast3r/asmk
```

### 1.5 Make `mast3r` importable outside the pipeline

The pipeline injects `mast3r/` into `sys.path` itself, so this step is not
needed to *run* the pipeline. It **is** needed for any interactive
`import mast3r` (e.g. from a Python shell or a notebook):

```bash
uv run pip install -e mast3r/ --no-deps
```

Alternatively, put it on `PYTHONPATH` permanently:

```bash
echo 'export PYTHONPATH="$HOME/SpectraBreast-Full/mast3r:$HOME/SpectraBreast-Full/mast3r/dust3r:$PYTHONPATH"' >> ~/.bashrc
source ~/.bashrc
```

### 1.6 MASt3R weights

`vision.mast3r.model_name` defaults to a Hugging Face repo ID:

```yaml
model_name: naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric
```

The weights (~2.5 GB) are loaded via `AsymmetricMASt3R.from_pretrained(...)` and
are **downloaded automatically on first run** into `$HF_HOME`. Nothing to do
manually.

To use a local checkpoint instead — e.g. on a compute node with no internet —
download it once:

```bash
mkdir -p checkpoints && cd checkpoints
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
cd ..
```

and point the config at the file:

```yaml
vision:
  mast3r:
    model_name: checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
```

**VGGT-Omega weights** — the Hugging Face repo `facebook/VGGT-Omega` is gated
(FAIR Noncommercial Research License): request access on
<https://huggingface.co/facebook/VGGT-Omega>, then log in once in the model's
environment (`uv run hf auth login`, same `HF_HOME` as the jobs). The
checkpoint of `vision.vggt_omega.variant` is then downloaded on first use into
`$HF_HOME` (`Setup_env.sh vggt_omega` does it already):

| `variant` | Checkpoint | Input | Authors' note |
| --- | --- | --- | --- |
| `512` (default) | `vggt_omega_1b_512.pt` | 512 | in-the-wild use |
| `416` | `vggt_omega_1b_416_reproduce.pt` | 416 | reference for benchmarks |

A local file works too: `vision.vggt_omega.checkpoint: checkpoints/vggt_omega_1b_512.pt`.

**Pi3 / DA3 / MapAnything weights** — public Hugging Face repos, downloaded on
first use into `$HF_HOME` (`Setup_env.sh <model>` already fetches the default
variant). `checkpoint` may point at a local copy instead.

| `vision.backend` | `variant` -> repo | Licence of the weights |
| --- | --- | --- |
| `pi3` | `x` -> `yyfz233/Pi3X` (default), `base` -> `yyfz233/Pi3` | see the repos (code BSD-3-Clause) |
| `da3` | `nested-giant-large-1.1` (default), `giant-1.1`, `large-1.1` -> `depth-anything/DA3...-1.1` | CC BY-NC 4.0 |
| `mapanything` | `nc` -> `facebook/map-anything` (default), `apache` -> `facebook/map-anything-apache` | CC BY-NC 4.0 / Apache 2.0 |
| `dust3r` | `512_dpt` (default), `512_linear`, `224_linear` -> `naver/DUSt3R_ViTLarge_BaseDecoder_<variant>` | CC BY-NC-SA 4.0 |

**Pow3R weights** — not on Hugging Face: `Setup_env.sh pow3r` downloads
`Pow3R_ViTLarge_BaseDecoder_512_linear.pth` (CC BY-NC-SA 4.0) from
<https://download.europe.naverlabs.com/ComputerVision/Pow3R/> into
`pow3r/checkpoints/`, where `vision.pow3r.checkpoint: null` looks for it.
**COLMAP** has no weights.

**Retrieval checkpoint** — only needed when `vision.mast3r.scene_graph` contains
`retrieval` (e.g. `retrieval-20-1`). With the default `scene_graph: auto` it is
never used, and `vision.mast3r.retrieval_model` can stay `null`. If you do
enable retrieval, set it to the ASMK codebook checkpoint path or the pipeline
raises at pair-construction time.

### 1.7 Robotic acquisition assets (robot PC only)

Only needed on the PC that drives the robot (`spectra acquire`, `spectra
calibrate`, the acquisition stage of `spectra full`). Vision and Registration
never use them, so skip this on Mufasa.

The robot PC does **not** need the full environment of §1.3 (no torch, no
MASt3R): the acquisition (`spectra/acquisition/acquire.py`, a library called by
the CLI) imports no reconstruction model. `uv sync --extra acquisition` installs
`pyrealsense2` (RealSense), `vmbpy` (Prosilica GC1020C, below), `trimesh` +
`python-fcl` (collision checks), `rerun-sdk` (live viewer) and `paramiko` (the
hand-off to Mufasa). The Fairino SDK is not on PyPI: it is the `Robot.py` copied
below (pure Python, standard library only).

What the robot PC installs follows `mufasa.enabled`:

| `mufasa.enabled` | Robot PC install | Runs here |
| --- | --- | --- |
| `true` | `uv sync --extra acquisition` (no torch, no GPU) | acquisition; vision + registration go to Mufasa |
| `false` | `uv sync --extra acquisition --extra processing` + MASt3R / ASMK (§1.3–§1.4), CUDA GPU | everything |

The heavy modules are imported only when vision / registration run on this
PC, so the light install is enough with `mufasa.enabled: true`. With `false`,
the CLI checks before anything starts (and before the robot moves) that the
`processing` packages, MASt3R and a CUDA GPU are there, and prints the command
to run if they are not.

The Fairino Python SDK and the FR5 URDF + meshes are **not** committed (they
are in `.gitignore`), so copy them into `spectra/acquisition/` by hand, e.g.
from the lab copy in `Fairino/VisuoServoing/`:

```bash
# Fairino Python SDK — only Robot.py is needed (no __init__.py, no build/)
mkdir -p spectra/acquisition/fairino
cp <FAIRINO>/fairino/Robot.py spectra/acquisition/fairino/

# FR5 URDF + meshes (official source: github.com/FAIR-INNOVATION/frcobot_ros2,
# folder fairino_description/) — keep the fairino_description/ folder name, the URDF
# references its meshes as package://fairino_description/meshes/...
mkdir -p spectra/acquisition/fairino_description/urdf spectra/acquisition/fairino_description/meshes
cp <FAIRINO>/fairino_description/urdf/fairino5_v6.urdf spectra/acquisition/fairino_description/urdf/
cp -r <FAIRINO>/fairino_description/meshes/fairino5_v6 spectra/acquisition/fairino_description/meshes/
```

Resulting layout:

```
spectra/acquisition/
  acquire.py
  ...
  fairino/
    Robot.py
  fairino_description/
    urdf/
      fairino5_v6.urdf
    meshes/
      fairino5_v6/
        base_link.STL  shoulder_link.STL  upperarm_link.STL  forearm_link.STL
        wrist1_link.STL  wrist2_link.STL  wrist3_link.STL
```

The paths are not configurable by default: `acquire.py` imports `fairino` from
its own folder, and collision checks + Rerun viz look for
`fairino_description/` there. To keep URDF + meshes elsewhere, set
`acquisition.collision.repo_dir` and `acquisition.viz.repo_dir` to the folder
that **contains** `fairino_description/`.

#### Camera: RealSense or Prosilica GC1020C

The flange holds one camera at a time, chosen by `acquisition.camera.type`
(`realsense` | `gc1020c`). Each camera has its own block under
`acquisition.camera` (resolution, intrinsics, `T_cam2gripper`, `camera_box`)
and its own calibration folder (§3.4); the code is in
`spectra/acquisition/cameras.py`. The GC1020C is a GigE Vision camera driven
through Allied Vision **Vimba X**:

1. Install Vimba X on the robot PC: it provides the GigE transport layer (and
   the Visual C++ runtime `vmbpy` needs). Vimba X Viewer must see the camera
   before the pipeline can.
2. `uv sync --extra acquisition` installs `vmbpy` (the first sync after this
   change also adds it to `uv.lock`; commit the updated lock).
3. Give the network adapter the camera is plugged into an address on the
   camera's subnet, e.g. camera `192.168.1.121` → PC `192.168.1.50` /
   `255.255.255.0`. If frames arrive incomplete (e.g. USB-Ethernet adapter,
   MTU 1500), set `acquisition.camera.gc1020c.packet_size: 1500`.
4. Only one program at a time can stream from the camera: close Vimba X Viewer
   / arv-viewer before `spectra acquire` / `spectra calibrate`.
5. Calibrate it with `type: gc1020c` (§8). It has no factory intrinsics, so the
   acquisition refuses to start without its `intrinsics_opencv.json` and
   `cam2gripper.txt`; it also refuses while `acquisition.camera.gc1020c.camera_box`
   (camera + lens + bracket envelope for the collision checks) is not measured.

#### Another robot laptop (Windows / Ubuntu / macOS)

Step by step, from a fresh laptop to the TUI driving the cell (camera driver,
network scripts per OS, URDF, calibration, Mufasa key):
[docs/SETUP_NEW_PC.md](docs/SETUP_NEW_PC.md). The URDF + meshes come from
`uv run python spectra/scripts/get_fairino_urdf.py` on every OS (pinned files).

#### macOS robot PC (Apple Silicon)

Vimba X / `vmbpy` have no Apple Silicon build, so on macOS the GC1020C is driven
through **Aravis** (`acquisition.camera.gc1020c.driver: auto` picks it when
`vmbpy` is missing):

```bash
brew install aravis gobject-introspection pkg-config
PKG_CONFIG_PATH=/opt/homebrew/lib/pkgconfig uv sync --extra acquisition   # builds pygobject
```

Network (robot `192.168.58.2`, camera `192.168.1.121`, same switch, USB adapter
`en7`): the camera subnet comes from the "GC1020C Camera" network service
(`192.168.1.50/24`); the robot subnet is a temporary alias:

```bash
sudo spectra/scripts/net_up.sh     # adds 192.168.58.50/24 to the adapter (gone on unplug/reboot)
sudo spectra/scripts/net_down.sh   # removes it
uv run spectra hwcheck     # network + robot (joints, safety) + camera (fps), read-only
uv run spectra tui         # terminal UI + one Rerun window: 1 Run · 2 Robot · 3 Setup ·
                           # 4 Tests · 5 Logs · 6 Guide; live status pills and STOP on top
uv run spectra selftest --group offline   # the Tests tab from the terminal (--list)
uv run spectra show-results               # newest vision/registration .rrd into Rerun
```

Operator guide (also the TUI's Guide tab): [docs/CELL_GUIDE.md](docs/CELL_GUIDE.md).

The terminal app needs **System Settings → Privacy & Security → Local Network**,
otherwise every connection fails with "No route to host" (restart the app, or
the herdr/tmux server, after enabling it). Robot web UI: http://192.168.58.2.
The packet size is capped at the adapter MTU (1500) automatically.

---

## 2. Mufasa Setup

Same dependencies, different constraints: no `sudo`, and no system-wide `pip`
on the cluster. Everything installs into your own home directory instead.
`uv` itself needs no `sudo` — it installs to `~/.local/bin` via a user-space
script — and every dependency after that goes through `uv sync` / `uv run pip`
into a project-local `.venv`, exactly as in [§1](#1-local-setup). `Setup_env.sh`
runs that whole chain for you: it is the equivalent of steps
[1.3](#13-create-the-environment)–[1.5](#15-make-mast3r-importable-outside-the-pipeline)
above, packaged into one script so nothing needs to be typed by hand on the
cluster.

### 2.1 Clone everything on the login node

The script expects `mast3r/` and `mast3r/asmk/` to already be in place, so
clone them first — same commands as [1.1](#11-clone-the-repo) and
[1.2](#12-clone-mast3r-and-asmk-into-the-repo), run on the cluster:

```bash
cd ~
git clone https://github.com/Leo11P/SpectraBreast-Full.git
cd SpectraBreast-Full
git clone --recursive https://github.com/naver/mast3r.git mast3r
git clone https://github.com/jenicek/asmk.git mast3r/asmk
```

### 2.2 Run the setup script

```bash
bash spectra/scripts/2RunOnMufasa/Setup_env.sh                # = mast3r -> .venv        (run on the LOGIN node, NOT via sbatch)
bash spectra/scripts/2RunOnMufasa/Setup_env.sh vggt_omega     #          -> .venv-vggt_omega
bash spectra/scripts/2RunOnMufasa/Setup_env.sh dust3r         #          -> .venv (as mast3r) + DUSt3R weights
bash spectra/scripts/2RunOnMufasa/Setup_env.sh pow3r          #          -> .venv (as mast3r) + Pow3R checkpoint
bash spectra/scripts/2RunOnMufasa/Setup_env.sh colmap         #          -> .venv-colmap
```

Once per model you use (and again after a change of `pyproject.toml`).
`Setup_env.sh` works on the repo it lives in (`~/SpectraBreast-Full` on Mufasa; on a local Linux GPU PC wherever it is cloned). It
installs `uv` if absent (no `sudo` needed) and runs
`uv sync --extra processing --extra <model>` in the model's environment
(environment and extra from `spectra/vision/backends/registry.py`). For
`mast3r`, `dust3r` and `pow3r` (same environment) it then checks that `mast3r/` and `mast3r/asmk/` exist, installs the
MASt3R and dust3r requirements, cythonizes and installs ASMK (replacing the
manual pip commands from §1.3–§1.5); for `vggt_omega` it downloads the
weights (§1.6; `VGGT_VARIANTS="512 416"` for both). It ends with a smoke test
of `torch`, CUDA visibility, `import spectra`, the model's packages and
`cv2.aruco`. Jobs sent with `mufasa.enabled: true` run in the environment of
`vision.backend` and refuse to start if it is missing; `run_spectra.sh` takes it
from `BACKEND=<model> sbatch spectra/scripts/2RunOnMufasa/run_spectra.sh`.


### 2.3 MASt3R weights

Same behaviour as [1.6](#16-mast3r-weights) — the weights download
automatically into `$HF_HOME` on first run. If the node you run on has no
internet access, download the checkpoint once as described there and point
`vision.mast3r.model_name` at the local file.

---

## 3. Dataset layout

Everything lives under two roots, set in the YAML as `data_root` (default
`DATA`) and `results_root` (default `RESULTS`). Both are gitignored.

Paths are resolved **relative to the current working directory**, so always
invoke `spectra` from the repo root. Absolute paths are accepted anywhere.

### 3.1 Layout for `single`, `roi` and `sweep` modes

This is the layout the auto-derivation in `spectra/orchestrator.py` expects:

```
DATA/
├── input_vision/
│   └── <sample>/
│       ├── rgb/                                              ← RGB images
│       │   └── *.jpg | *.png | *.bmp | *.tif | *.tiff | *.webp
│       ├── poses/                                            ← optional
│       │   ├── pose_0000.txt
│       │   ├── pose_0001.txt
│       │   └── ...
│       └── camera_parameters/                                ← optional
│           ├── intrinsics.npy      (3×3)
│           ├── distortions.npy     (1×N, optional)
│           └── camera2ee.npy       (4×4 or 3×4, optional)
│
└── input_registration/
    └── <sample>/
        ├── <sample>_raw.hdr        ← ENVI header (plus its .img / .raw / .bin data file)
        └── <sample>_raw.png        ← LiveView RGB, ROI mode only
```

- If `<sample>/` has no `rgb/` subfolder, the images are read directly from
  `<sample>/`.
- The vision folder may carry a device suffix, `<sample>_<device>/` (e.g.
  `SB021_iphone`, `SB021_realsense`). An exact `<sample>/` wins; otherwise the
  suffix containing `iphone`, otherwise the first alphabetically.

### 3.2 Layout for `batch` mode

Batch discovery (`spectra/registration/batch.py`) uses the **same** layout as
§3.1: it scans every subdirectory of `DATA/input_registration/`:

```
DATA/
└── input_registration/
    └── <sample>/
        ├── <sample>_raw.hdr
        └── <sample>_raw.png        ← only when registration.batch.roi_mode: true
```

Samples are optionally filtered by `registration.batch.sample_regex`, and any
sample missing its `.hdr`, `surface_mesh.ply` or `aruco_markers_3d.json` is
skipped (with a printed reason). Mesh and ArUco JSON are read from
`RESULTS/<dd-mm-yyyy>/<sample>/<model>/vision/` for `results_date` (today by default),
falling back to the most recent dated run that has both files.

### 3.3 Pose file format

One file per image, named `pose_*.txt`, sorted lexicographically and zipped
against the sorted image list. If the number of pose files differs from the
number of images, **all** poses are ignored (Vision prints a `[WARNING]` and
runs RGB-only SfM). Each file holds **6 whitespace-separated numbers** on one
line — the **end-effector (flange)** pose in the world/robot-base frame, which
Vision composes with `camera_parameters/camera2ee.npy` (identity if absent):

```
X Y Z ROLL PITCH YAW
```

- Translation in **metres** (`translation_scale = 1.0`).
- Angles in **radians** (`angles_in_degrees = False`).
- Convention `ROLLPITCHYAW`: `R = Rz(yaw) · Ry(pitch) · Rx(roll)`.

Both `poses/` and `camera_parameters/` are fully optional. The poses are used
only by `vision.mast3r.pipeline_variant: dense`, where they make the reconstruction
metric. With `sfm` (the default) MASt3R-SfM estimates its own cameras at an
arbitrary scale, so the poses are ignored and the metric scale always comes from
the ArUco edge length (`vision.aruco.marker_edge_length_mm`). The vision log
prints the median marker edge in the output frame next to the configured value.

### 3.4 Camera calibration layout

Fixed, under `data_root`, one folder per camera (`acquisition.camera.type`):
`camera_calibration/` for the RealSense, `camera_calibration_gc1020c/` for the
Prosilica GC1020C, same layout. Written and read by `spectra calibrate` (§8):

```
DATA/
└── camera_calibration/                 (camera_calibration_gc1020c/)
    ├── input/
    │   ├── calibration/     imgXXXX.png + posaXXXX.txt (+ intrinsics_realsense.json)
    │   └── validation/      imgXXXX.png + posaXXXX.txt
    └── output/
        ├── calibration/     cam2gripper.txt, matrici_4x4.txt, gripper2base.txt,
        │                    kept_images.txt, intrinsics_used.json
        ├── intrinsics/      intrinsics_opencv.json
        └── validation/      validation_report.csv, overlay_X/, overlay_Y/
```

`posaXXXX.txt` holds the flange pose as read from the controller: `x,y,z,rx,ry,rz`
in mm and degrees (convention `acquisition.robot.euler_order`).



## 4. CLI reference

Installed as the `spectra` console script; with no arguments it opens the menu
of the [Quick start](#quick-start). `-c`, `--config` defaults to
`configs/default.yaml` of the repository in every command. All three forms are
equivalent:

```bash
uv run spectra ...
uv run python -m spectra ...
uv run python -m spectra.cli ...
```

**Where it runs** is set once in the YAML. Default: **`simba.enabled: true`**,
the GPU workstation on the robot-cell switch (see [simba](#simba-gpu-workstation)
below), which runs exactly what the Mufasa column says, without SLURM.
`mufasa.enabled` (Mufasa, SLURM) is **deprecated**; never both at once.

| Command | `mufasa.enabled: true` | `mufasa.enabled: false` |
| --- | --- | --- |
| `spectra full` | acquisition here → vision + registration on Mufasa | acquisition → vision → registration here |
| `spectra vision` | on Mufasa | here (CUDA GPU required) |
| `spectra registration` | on Mufasa | here |
| `spectra acquire` | acquisition only, here | acquisition only, here |
| `spectra calibrate` | here (robot PC) | here (robot PC) |
| `spectra validate` | on Mufasa (`summary`: here) | here (§9) |

"On Mufasa" means: upload what the stage needs (unless already there), `sbatch`
a job that runs it on a GPU node, wait, download the selected results here (see
[`remote.py`](#remotepy-mufasa-hand-off)). Every job is launched from this PC
with this PC's config.
Inside a SLURM job `mufasa.enabled` is ignored and everything runs on the node.

### simba (GPU workstation)

`simba` (RTX 2060 SUPER 8 GB, Ubuntu) sits on the same switch as the robot and
the camera, at **192.168.50.1** (this PC: alias 192.168.50.2, added by
`spectra/scripts/net_up.sh` / NetSet). Fallbacks, in order: `simba.local` (mDNS, also over
IPv6 link-local, no IPv4 setup needed), then `simba.tailscale_host` once set.
`python -m spectra.simba` prints the route in use; the TUI shows it in the top
bar (SIMBA LAN / mDNS / tailscale).

- **One-time, on simba:** `sudo bash spectra/scripts/simba_setup.sh` (hostname, a
  persistent static profile on eno1, no sleep). Already done.
- **No internet on simba:** before every job this PC's `spectra/` is mirrored
  into `simba.repo_dir` (`~/SpectraBreast-run`, with `DATA/` and `RESULTS/`), and
  the job runs with the model environments of `simba.env_dir`
  (`~/Desktop/SpectraBreast-Full/.venv*`, `mast3r/`, `pow3r/`), offline weights
  from `~/.cache/huggingface`. A new model environment must be built there with
  `Setup_env.sh <model>` while simba has internet.
- **Jobs:** a detached process started over SSH (`nohup setsid`), one at a time
  (`flock` on `~/.cache/spectra_jobs/gpu.lock`); log in
  `RESULTS/<date>/<sample>/<model>/_job/job-<id>.out` on simba. Stop one with
  `python spectra/acquisition/remote.py --cancel <id>`.

### `spectra vision`

3D reconstruction with the model of `vision.backend` (§7.4) + ArUco, here or on
Mufasa (`mufasa.enabled`).

| Flag | Default | Meaning |
| --- | --- | --- |
| `-c`, `--config` PATH | `configs/default.yaml` | YAML config (unified or legacy vision-only) |
| `--sample` TEXT | from YAML | Override `sample_name` for this run |
| `-s`, `--set` KEY=VAL | — | Dotted override, repeatable |
| `--dry-run` | off | Resolve paths, print the config, run nothing |

### `spectra registration`

HSI → mesh registration, here or on Mufasa (`mufasa.enabled`). Requires Vision
outputs to exist already: on Mufasa it uses the vision run already there, or
this PC's if newer. `--mode batch` runs only here.

| Flag | Default | Meaning |
| --- | --- | --- |
| `-c`, `--config` PATH | `configs/default.yaml` | Unified YAML (needs a `registration:` section) |
| `--sample` TEXT | from YAML | Override `sample_name`; also the output filename prefix |
| `--mode` TEXT | from YAML | `single` \| `roi` \| `batch` \| `sweep` |
| `-s`, `--set` KEY=VAL | — | Dotted override, repeatable |
| `--cpu` | off | Force CPU raycasting even when a GPU is available |
| `--dry-run` | off | Validate paths, print the config, run nothing |

### `spectra full`

The stages listed in `stages:` (default `["acquisition", "vision", "registration"]`)
on one sample: acquisition on this PC, then vision → registration here or on
Mufasa (`mufasa.enabled`). Drop `"acquisition"` from `stages` to re-run
vision/registration on a sample already acquired. Before the robot moves it
checks that the rest can run: SSH login + repo on Mufasa, or a CUDA GPU here.

| Flag | Default | Meaning |
| --- | --- | --- |
| `-c`, `--config` PATH | `configs/default.yaml` | Unified YAML with both stage sections |
| `--sample` TEXT | from YAML | Override `sample_name` |
| `-s`, `--set` KEY=VAL | — | Dotted override, repeatable (not for `acquisition.*`) |
| `--cpu` | off | Force CPU raycasting in Registration |
| `--force-vision` | off | Re-run Vision even if its outputs exist (here; on Mufasa it always runs) |
| `--overwrite` | off | Acquisition: replace an existing acquisition for the same sample |
| `--no-viz` | off | Acquisition: disable the Rerun viewer |
| `--dry-run` | off | Print the plan (and the Mufasa run config), run nothing |
| `--preview` | off | Acquisition preview only (= `spectra acquire preview`), nothing else starts |

**Vision is skipped automatically** when both `RESULTS/<dd-mm-yyyy>/<sample>/<model>/vision/surface_mesh.ply`
and `RESULTS/<dd-mm-yyyy>/<sample>/<model>/vision/aruco_markers_3d.json` already exist
for `results_date` (today by default), unless the acquisition just ran. Use
`--force-vision` to override. Which stages run at all is also gated by the
`stages:` list in the YAML — `spectra vision` and `spectra registration` ignore it.

### `spectra detect`

2D ArUco detection only (no reconstruction) — quick check that markers are
visible in a folder of images.

| Flag | Default | Meaning |
| --- | --- | --- |
| `INPUT_FOLDER` | required | Folder of RGB images |
| `OUTPUT_FOLDER` | required | Receives `json/` and `annotated/` |
| `--dict` TEXT | `4x4_50` | ArUco dictionary |
| `--draw-scale` FLOAT | `2.0` | Scale of the drawn markers in `annotated/` |

### `spectra viewer`

Local 3D viewer (Gradio) for the runs under a results folder.

| Flag | Default | Meaning |
| --- | --- | --- |
| `-r`, `--results-dir` PATH | `RESULTS` | Folder to browse |
| `--host` TEXT | `127.0.0.1` | Bind address |
| `--port` INT | `7860` | Port |
| `--share` / `--no-share` | off | Public Gradio link |
| `--no-browser` | off | Do not open the browser |

### `spectra calibrate`

Hand-eye (camera → flange) and intrinsics of the robot camera, with validation.
Robot PC only (§8). `spectra calibrate [MODALITY] [STEP]`; without a modality
it runs the whole procedure: calibration acquisition → intrinsics → hand-eye →
validation acquisition → validation.

```bash
uv run spectra calibrate                         # everything
uv run spectra calibrate calibration acquire     # drag-mode views only
uv run spectra calibrate calibration calibrate   # hand-eye on the saved views
uv run spectra calibrate calibration             # = full: acquire + calibrate
uv run spectra calibrate intrinsics              # OpenCV intrinsics
uv run spectra calibrate hsi                     # hyperspectral camera intrinsics (no robot)
uv run spectra calibrate validation validate     # metrics X / Y
uv run spectra calibrate validation              # = full: acquire + validate
uv run spectra calibrate probe                   # probe tip: pivot acquisition + solve
uv run spectra calibrate probe calibrate         # solve again on the saved poses
```

The older form with `--modality` still works
(`uv run spectra calibrate --modality calibration acquire`).

`hsi` calibrates the hyperspectral camera from still images in
`DATA/HSI_calibration/{Chessboard,Aruco}/` (any image names). Each board set is
calibrated on its own; the one with the lower RMS reprojection error is written
to `DATA/HSI_calibration/output/intrinsics/intrinsics_opencv.json` (same format
as the robot camera's, plus `board` and both `candidates`). Board geometry,
folders and `calibrateCamera` flags: `calibration.hsi` in the config.

`probe` calibrates the probe tip (TCP) by pivoting, with the probe as it is (flat
tip, no fixture). `acquire`: drag mode; keep the flat face in a fixed conical
seat (a countersink) and change the orientation, ENTER saves the flange pose,
q/Esc closes. The window shows the number of poses, the excursion about the two
horizontal axes (warning below `min_tilt_span_deg`) and the tilt of the current
pose from the mean (warning above `max_tilt_deg`: the probe shoulder may touch
the seat). Each acquisition is a new folder in `DATA/probe_calibration/input/`.
`calibrate`: least-squares pivot with outlier rejection, then the face centre
`p_face = p_pivot + r·tan(α)·a` (the pivot of a flat face of radius r in a cone of
half-angle α is r·tan(α) behind it), with `a` the probe axis from `Probe.stl`.
Result in `DATA/probe_calibration/output/tcp.json` (face centre, axis,
`T_flange_tip`, residuals and the residual expected from the flat face, CAD
difference, dispersion over sessions); Rerun uses it for the tip frame.
Measure the face radius and set `calibration.probe.tip_radius_mm` first.

| Flag / argument | Default | Meaning |
| --- | --- | --- |
| `MODALITY` (or `-m`, `--modality`) | — (everything) | `calibration` \| `validation` \| `intrinsics` \| `hsi` \| `probe` |
| `STEP` | `full` | `calibration`, `probe`: `acquire` \| `calibrate` \| `full`; `validation`: `acquire` \| `validate` \| `full`; none for `intrinsics` and `hsi` |
| `-c`, `--config` PATH | `configs/default.yaml` | Unified YAML (needs a `calibration:` section) |

The acquisition steps need `uv sync --extra acquisition` and the Fairino SDK
(§1.7); intrinsics, hand-eye and validation are offline and run with the core
install.

### `spectra acquire`

Fairino FR5 + RealSense or Prosilica GC1020C (`acquisition.camera.type`)
acquisition with visual servoing, through the `spectra` console script.
Acquisition only: it never submits anything, `spectra full` chains vision +
registration after it. It needs `uv sync --extra acquisition` (camera SDKs,
collision checks), not the `processing` extra (§1.7).
`spectra acquire [MODE]`:

```bash
uv run spectra acquire                  # run: the acquisition (the robot moves)
uv run spectra acquire verify           # check the transformation chain, robot still
uv run spectra acquire preview          # bootstrap + planned poses in Rerun, robot still
uv run spectra acquire live             # camera view only (focus), no robot
uv run spectra acquire reset            # reset the robot errors
uv run spectra acquire --sample SB021   # another sample than sample_name
```

Recommended order: `verify` after changing intrinsics, hand-eye, Euler
convention or marker size; `preview` to check the planned poses; then the
acquisition.

**What is on the flange** (`acquisition.end_effector.mount`): `gc1020c`,
`probe`, `gc1020c+probe`, `realsense`, `realsense+probe`. It sets the geometry
of the collision checks (end effector vs every link except `wrist3_link`, floor,
sample cube) and what Rerun draws on the flange (`world/collision/`):

| mount | geometry |
| --- | --- |
| `gc1020c` | `DATA/STLcomponenti/Connector + GC1020C.stl` |
| `probe` | `Connector + probe.stl` (+ probe tip frame) |
| `gc1020c+probe` | `Connector + probe + GC1020C.stl` (+ probe tip frame) |
| `realsense` | the RealSense `camera_box` (no CAD), placed with its hand-eye |
| `realsense+probe` | `camera_box` + `Connector + probe.stl` (provisional) |

The STL are in the CAD assembly frame (mm); `cad_to_flange` places them on the
flange (controller tool 0): the centre of the connector's flange face and the
CAD directions of the flange Z and X axes. A mesh closer than `margin_mm` to a
link counts as a collision. The camera of the mount must be
`acquisition.camera.type`, and a mount without camera cannot acquire. When the
camera hand-eye exists, the log compares it with the lens axis of the CAD
(`[end_effector] camera CAD vs hand-eye ...`): a large offset means the
connector is rotated on the flange with respect to `cad_to_flange.x_axis`.

With the GC1020C a live camera window is open during the acquisition
(`acquisition.camera.gc1020c.live_view`, on by default): current pose, phase
(moving / centring / settling / shot / saved), images saved and the focus value.
Closing it does not stop the acquisition; `NO SIGNAL` means the camera is not
streaming (see the reconnection above).

If the sample is a validation phantom (`validation.phantoms`, picked by the sample
name as in `spectra validate`, e.g. `T1_P1_R1` -> `T1`), Rerun also shows its STL
(cassette + target) where the markers seen in the bootstrap place it: rigid fit
of the corners of `validation.fixture_table` (CAD) onto them, RMS printed as
`[phantom] ... corner RMS`. Display only: it does not change the poses.

To set the focus without the robot: `uv run spectra acquire live` opens a live window of the
camera only (no robot, no hand-eye or intrinsics needed, nothing saved) with a
`focus` value (sharpness of the green box): turn the lens focus ring until it is at
its maximum. `q` / Esc quits, `r` resets the max.

To check the plan before a full run: `uv run spectra acquire preview`
(also `uv run spectra full --preview`). The robot is read but
does not move, all the planned poses are shown in Rerun, nothing is saved and
vision / registration do not start. On the `plan` timeline of Rerun the robot,
with what is on the flange, goes through the planned sequence (joint-space
moves, like MoveJ): scrub it to look at the end effector against the arm, floor
and sample; configurations in collision get a red point with the reason.

Without the robot and the camera: `uv run spectra acquire preview --offline`.
Same plan, collision checks and Rerun, with the URDF kinematics (closed-form IK,
within 0.4 mm / 0.1 deg of the controller on T3_P1_R2) instead of the
controller. The sample is placed by `acquisition.offline.target_mm` or, if null,
where the optical axes of the latest acquisition meet; the robot starts with the
camera `start_height_mm` above it. It needs the hand-eye and the intrinsics
calibration files, not the camera SDK. The IK branch numbers are not the
Fairino ones, so before a real run do the normal `preview` with the robot.

With the GC1020C, if the camera disconnects during a run the acquisition waits
for it (`acquisition.camera.gc1020c.reconnect_timeout_s`, 600 s by default) and
resumes at the same pose once it streams again. The RealSense is not covered.

| Flag / argument | Default | Meaning |
| --- | --- | --- |
| `MODE` (or `-m`, `--mode`) | `run` | `run` \| `verify` \| `preview` (old name `dry-run`) \| `live` \| `reset` |
| `-c`, `--config` PATH | `configs/default.yaml` | Unified YAML (needs an `acquisition:` section) |
| `--sample` TEXT | from YAML | Override `sample_name`; output goes to `DATA/input_vision/<sample>/` |
| `--ip` TEXT | `acquisition.robot.ip` | Robot controller IP |
| `--no-viz` | off | Disable the Rerun viewer |
| `--overwrite` | off | Replace an existing acquisition for the same sample |
| `--offline` | off | `preview` only: no robot and no camera (URDF kinematics, `acquisition.offline`) |

ArUco dictionary and marker edge length are read from `vision.aruco`. The
Fairino SDK (`spectra/acquisition/fairino/`) and the FR5 URDF + meshes
(`spectra/acquisition/fairino_description/`) are not versioned: copy them there
locally before running (§1.7). `spectra/acquisition/acquire.py` is a library
(entry point `run()`), not a script: run it through `spectra acquire` /
`spectra full`.

### `remote.py` (Mufasa hand-off)

Runs on this PC and is what "on Mufasa" means above: `spectra full`,
`spectra vision` and `spectra registration` call it when `mufasa.enabled` is
true. On Mufasa everything lives in the repo clone `mufasa.repo_dir`, with the
same layout as here:

```
<repo_dir>/DATA/input_vision/<sample>/          inputs, kept between jobs
<repo_dir>/DATA/input_registration/<sample>/
<repo_dir>/RESULTS/<dd-mm-yyyy>/<sample>/<model>/
    vision/  registration/                      results (all of them stay here)
    _job/    run_config.yaml, job.slurm, slurm-<jobid>.out
```

Inputs go by sample name and only what is missing or changed is uploaded (same
size and modification time = already there; same size but another time, e.g.
data copied there by hand, is compared by SHA-256):

| Stage | Input on Mufasa |
| --- | --- |
| vision | `DATA/input_vision/<sample>/` mirrored from this PC (stale files removed), checked against `SHA256SUMS` |
| registration | `DATA/input_registration/<sample>/` from this PC; if it is not here, the copy already on Mufasa is used |
| registration without vision | the vision run already on Mufasa, or this PC's when it is the one the pipeline would pick (same date, or newer) |

Then it submits `spectra full` for those stages with `sbatch` (vision always
re-runs: `RESULTS/` on Mufasa is shared between jobs), waits for the job and
downloads only `mufasa.pull_patterns` of the stages that ran — by default the
registration Excel reports and the spectral Rerun recording
(`registration/*.xlsx`, `*.rrd`, `*.rbl`) — into the local
`RESULTS/<dd-mm-yyyy>/<sample>/<model>/` (plus `validation/registration/*` and
`validation/timing/*`, §9.6). The download is done by a process detached from
the terminal (`mufasa.detach_pull: true`, needs `ssh_key_path`): closing the
terminal, or Ctrl-C, stops only the waiting, not the download. Its log is
`RESULTS/<dd-mm-yyyy>/<sample>/<model>/_job/pull_<jobid>.log`; it retries for an hour
if the connection drops. In `spectra full`, without the HSI cube
(here or on Mufasa) only Vision runs. CLI overrides (`--sample`, `--date`,
`--mode`, `--set`) travel with the job. Paths set by hand in the YAML
(`vision.input.*`, `registration.paths.*`) are refused: on Mufasa every path is
derived from `sample_name`. Use it by hand to (re)submit a sample:

```bash
python spectra/acquisition/remote.py --sample SB021
python spectra/acquisition/remote.py --sample SB021 --stages registration
python spectra/acquisition/remote.py --sample SB021 --no-wait   # submit and return
python spectra/acquisition/remote.py --sample SB021 --dry-run   # what would be uploaded
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--config` PATH | `configs/default.yaml` | Unified YAML (needs `mufasa.enabled: true`) |
| `--sample` TEXT | from YAML | Sample name |
| `--stages` ... | `stages` in the YAML | `vision` and/or `registration` |
| `--no-wait` | off | Submit and return, do not wait for the job |
| `--no-pull` | off | Do not download the results |
| `--dry-run` | off | Print what would be uploaded and the run config, send nothing |

Requirements: this PC on the Polimi LAN or VPN, an SSH key authorised on
Mufasa (`mufasa.ssh_key_path`; `null` asks for the password), the repo cloned
at `mufasa.repo_dir` with `Setup_env.sh` done. The QOS allow one job at a time
(`MaxSubmit=1`).

The marker edge length is set only in `configs/default.yaml`
(`vision.aruco.marker_edge_length_mm`; any other config or `--set` that sets it
is rejected). Each submitted run carries its own copy of the local config,
`RESULTS/<dd-mm-yyyy>/<sample>/<model>/_job/run_config.yaml` on Mufasa (without the
`acquisition:`, `calibration:` and `mufasa:` sections, so the job never submits
again, and with `results_date` pinned to the submission day), and the job points
`SPECTRA_DEFAULT_CONFIG` at it: for that run it is the default config, so the
`configs/default.yaml` of the repo on Mufasa is neither read nor modified and
the two never need to be kept in sync by hand.

---

## 5. Running locally

With `mufasa.enabled: false` and the `processing` extra installed (§1.3).
Requires a CUDA GPU for MASt3R-SfM (checked before anything runs). Registration falls back to CPU raycasting (`--cpu`),
Vision does not.

Either prefix everything with `uv run`:

```bash
cd ~/SpectraBreast-Full
uv run spectra full
```

or activate the venv once:

```bash
source .venv/bin/activate
spectra full
```

---

## 6. Running on Mufasa (SLURM)

The maintained route on Mufasa is the native `uv` environment. One-time setup
is covered in [§2](#2-mufasa-setup) — this section assumes that's already done.

### 6.1 Submitting a job

```bash
mkdir -p logs
sbatch spectra/scripts/2RunOnMufasa/run_spectra.sh
```

`run_spectra.sh` requests:

| Resource | Value |
| --- | --- |
| `--partition` | `jobs` |
| `--qos` | `gpuwide` |
| `--gres` | `gpu:4g.20gb:1` (one 20 GB MIG slice) |
| `--cpus-per-task` | `8` |
| `--mem` | `64G` |
| `--time` | `12:00:00` |
| `--output` / `--error` | `./logs/run_spectra-%j.{out,err}` |


### 6.2 Choosing what the job runs

`run_spectra.sh` is a thin wrapper. The stage is a single line near the bottom
of the file — edit it:

```bash
uv run --extra processing spectra vision --config configs/default.yaml
#uv run --extra processing spectra registration --config configs/default.yaml
#uv run --extra processing spectra full --config configs/default.yaml
```

Inside the job `mufasa.enabled` is ignored and the `acquisition` stage is
skipped (no robot on the cluster).

### 6.3 Monitoring

```bash
squeue -u $USER
tail -f logs/run_spectra-<jobid>.out
tail -f logs/run_spectra-<jobid>.err
scancel <jobid>
```

### 6.4 Getting results back

`RESULTS/` stays in the home directory on the cluster:

```bash
# from your local machine
rsync -avz mufasa:~/SpectraBreast-Full/RESULTS/<dd-mm-yyyy>/SB021/ ./RESULTS/<dd-mm-yyyy>/SB021/
```

Pull just the small artifacts (Excel reports, PNGs, JSON) when the point clouds
aren't needed — a full run's `RESULTS/` can be several GB.

---

## 7. Outputs

Everything goes under `RESULTS/<dd-mm-yyyy>/<sample>/<model>/`, one subfolder per
stage. `<model>` is the reconstruction model, `vision.backend` plus its variant
(`mast3r-sfm`, `mast3r-dense`, ...): two models run on the same sample on the
same day never overwrite each other, and registration / validation use the
vision run of the model set in the config. The date folder is the run day (or
`results_date` when set); re-running the same stage with the same model on the
same day overwrites it.

The model is chosen with `vision.backend` (default `mast3r`); each model has
its own section in the config (`vision.mast3r`, ...) with all its parameters,
so switching model means changing only that key. Results saved before the
model level existed (`RESULTS/<dd-mm-yyyy>/<sample>/vision/`, ...) are moved
into it by `python scripts/migrate_results_layout.py` (dry run; `--apply` to
move; `--model mast3r-sfm` for folders whose model cannot be read).

```
RESULTS/
└── <dd-mm-yyyy>/
    ├── _batch/<model>/batch_summary.xlsx         aggregate Excel (batch mode only)
    └── SB021/
        └── mast3r-sfm/                         <model>: vision.backend + variant, one folder per model
            ├── vision/
            │   ├── surface_mesh.ply                    ← consumed by Registration
            │   ├── aruco_markers_3d.json               ← consumed by Registration
            │   ├── cloud.ply                           fused RGB point cloud (CloudCompare)
            │   ├── cloud.npz                            points / colors / confidence
            │   ├── surface.ply                         surface point cloud, with normals
            │   ├── surface.npz                         surface arrays
            │   ├── camera_poses_output_frame.npy       [V,4,4] camera poses, output frame
            │   ├── intrinsics_original_frame.npy       [V,3,3] K at original resolution
            │   ├── intrinsics_network_frame.npy        [V,3,3] K at network resolution
            │   ├── sim3_to_output_frame.npy            4×4 Sim(3), backend → output frame
            │   ├── aruco_bundle_adjustment.json        per-marker/per-view reproj RMSE (if BA on)
            │   ├── reconstruction_metadata.json        run summary — read this first
            │   ├── timings.json                        per-phase wall-clock
            │   ├── run.yaml / run.json                 fully resolved config for this run
            │   ├── aruco_detections/
            │   │   ├── json/                           per-image 2D detections
            │   │   └── annotated/                      images with markers drawn
            │   └── rerun/
            │       └── spectra.rrd                     Rerun recording (if rerun.save_rrd)
            │
            ├── registration/
            │   ├── spectral_pointcloud_SB021.ply             spectral cloud (export.ply)
            │   ├── spectral_pointcloud_SB021_xyz.bin         float32 memmap, (N,3)
            │   ├── spectral_pointcloud_SB021_spectra.bin     float32 memmap, (N,bands)
            │   ├── spectral_pointcloud_SB021_wavelengths.npy wavelengths in nm
            │   ├── spectral_pointcloud_SB021_meta.npy        int64 [N,3,N,bands] — memmap shapes
            │   ├── spectral.rrd                              Rerun: band + PCA views (if rerun.enabled)
            │   ├── spectral.rbl                              Rerun layout (if rerun.save_rbl)
            │   ├── spectral_pointcloud_SB021_pnp.*           same cloud via PnP (registration.pnp)
            │   ├── SB021_registration_errors.xlsx            2D/3D errors + Timings + PnP sheets
            │   ├── SB021_pnp.json                            PnP pose, errors, PnP vs homography
            │   ├── SB021_pnp_reprojection.png                detected vs PnP-projected ArUco corners
            │   ├── SB021_pnp_view_angle.png                  viewing angle of each surface point
            │   ├── SB021_registration.png                    HSI + render overlay with ArUco
            │   ├── SB021_coverage.png                        HSI → mesh coverage map
            │   ├── SB021_render_pc_topview.png               orthographic top-view render
            │   ├── SB021_render_pc_depth.npy                 depth map for that render
            │   └── SB021_render_pc_turbo.png                 TURBO-colormapped depth
            │
            └── .mast3r_sfm_cache/                      intermediate SfM cache, safe to delete
                                                        (removed automatically when vision.output.clean_sfm_cache: true)
```

### 7.1 Output frame

Every Vision output (mesh, clouds, camera poses, marker corners) is in the
ArUco frame, in metres:

| | Definition |
| --- | --- |
| z = 0 | best-fit plane through every reconstructed marker corner |
| +Z | normal to that plane, towards the cameras (up) |
| origin | centroid of the corners of `vision.aruco.frame_marker_ids` (null = every corner) |
| +X | from the centre of `x_axis_marker_ids[0]` to that of `x_axis_marker_ids[1]`, in the plane (null = dominant in-plane direction, not fixed between runs) |
| +Y | Z × X — the frame is right-handed |

A marker counts as reconstructed if it is seen in at least
`min_views_per_marker` images. If one of `frame_marker_ids` is missing, the
origin is computed from the others; the run says so in the log and in
`reconstruction_metadata.json` → `frame`, which also records the IDs used and
a check (camera rotations with det = +1, cameras above the plane).

Runs made before this frame was introduced were mirrored (Z negated by the old
`z_axis_points_down` option): their coordinates are not comparable with new
runs.

### 7.2 Metric scale

With `pipeline_variant: sfm` MASt3R reconstructs at an arbitrary scale; the
metric scale comes from the ArUco markers (`vision.aruco.scale_from`):

| `scale_from` | Scale from | Notes |
| --- | --- | --- |
| `markers` (default) | the edge of each marker, `marker_edge_length_mm` (~10 mm) | measure the black square, not the paper |
| `centers` | the distances between the marker centres, fitted (similarity) on the cassette table `centers_table` (default `DATA/validation/<validation.fixture_table>`) | ~50 mm baselines, independent of the edge; needs at least 4 markers of the table |

With `centers` the log and `reconstruction_metadata.json` → `aruco_alignment.scale_info`
report the residual of each centre after the fit, the scale with each marker
left out and how different the edge-based scale would be. On Mufasa the table
is synced with `DATA/validation/`. With the robot poses (`dense`) the frame is
already metric: the scale is only computed and checked.

### 7.3 MASt3R input zoom

MASt3R works on images of `image_size` (512) px: a 1280x800 photo is reduced
to 512x320 and the sample gets few pixels. With `vision.mast3r.zoom` MASt3R
gets the central 1/zoom of every image instead (the same window for all,
resized to 512): zoom x more pixels on the sample, same time, less background.

| `zoom` | MASt3R gets |
| --- | --- |
| `1` (default) | the whole image (off) |
| a number, e.g. `2` | the central 640x400 px of a 1280x800 image |
| `auto` | the largest zoom (<= `zoom_max`, 2.5) whose window keeps every detected ArUco corner with `zoom_margin` (0.9) around it |

Everything else uses the whole images: ArUco detection, colours, validation.
Intrinsics, camera poses and outputs are in the original pixels as usual. The
log gives the zoom, the view that limits it and the views where a fixed zoom
may cut the sample; `reconstruction_metadata.json` → `alignment_info.network_zoom`
records it; the crops MASt3R saw are in `<run>/inputs_mast3r_zoom/`. Above 2.5
(1280-px images) the window is only upsampled. Note that `mast3r.voxel_size`
is in the units of the cloud it is applied to: metres after bundle adjustment
or with `dense` (1.2 mm with 0.0012), which can throw away the detail gained.

### 7.4 Reconstruction models (`vision.backend`)

The model is a back-end (`spectra/vision/backends/<model>_backend.py`, listed in
`backends/registry.py`) with its own config section; everything before it
(EXIF, undistortion, ArUco detection) and after it (ArUco Sim3/BA, view
rejection, surface, outputs, registration, validation) is the same for every
model. `reconstruction_metadata.json` records `model`, `variant`,
`metric_frame` and, in `alignment_info`, the back-end's own details and its
peak GPU memory (`backend_peak_vram_gb`, also in the validation summary).

| | `mast3r` | `vggt_omega` | `pi3` | `da3` | `mapanything` |
| --- | --- | --- | --- | --- | --- |
| Method | pairwise + global alignment | feed-forward | feed-forward | feed-forward | feed-forward |
| Variants (folder name) | `sfm`, `dense` | `512`, `416` | `x`, `base` | `nested-giant-large-1.1`, `giant-1.1`, `large-1.1` | `nc`, `apache` |
| Calibrated K / robot poses in input | `dense` | no | `conditioning`: `k`, `kpose` (Pi3X) | `conditioning`: `kpose` | `conditioning`: `k`, `kpose` |
| Input resize | 512 long side | ~512² px, x16 | ~255k px, x14 | 504 long side, x14 | 518x392 (4:3) |
| Points kept | conf threshold | conf percentile 20 + edges | sigmoid(conf) > 0.1 + edges | conf percentile 40 + edges | model mask (+ edges) |
| Fusion voxel | `voxel_size` (cloud units) | `voxel_size_rel` x median depth | idem | idem | idem |

| | `dust3r` | `pow3r` | `colmap` |
| --- | --- | --- | --- |
| Method | pairwise + global alignment | pairwise (with priors) + global alignment | SfM + MVS (SIFT, incremental mapping, PatchMatch) |
| Variants (folder name) | `512_dpt`, `512_linear`, `224_linear` | one checkpoint | — |
| Calibrated K / robot poses in input | `conditioning`: `k`, `kpose` (fixed in the alignment) | `conditioning`: `k` (rays), `kpose` (+ relative pose), also fixed in the alignment | `conditioning`: `k` (fixed), `kpose` (triangulation on the robot poses) |
| Input resize | 512 long side, x16 | 512 long side, x16 | full resolution (`max_image_size`) |
| Points kept | conf > `min_conf_thr` + `clean_depth` (authors' demo) | idem | geometric-consistency filter of PatchMatch |
| Fusion voxel | `voxel_size_rel` x median depth | idem | idem |

`dust3r` / `pow3r`: every ordered pair of `scene_graph` (`auto` = complete up to
25 views, else `swin-5`), then DUSt3R's global alignment (`PointCloudOptimizer`,
authors' demo settings: 300 iterations, lr 0.01, linear schedule); its memory
grows with the number of pairs. `colmap` needs every image registered (the
pipeline needs a camera per view): an image left out stops the run.

Metric scale: always from the ArUco markers except `mast3r` `dense`; the
models' own scale (approximately metric for Pi3X, DA3 nested, MapAnything; the
robot's with `kpose`) shows in `aruco_markers_3d.json` → `scale_input_to_meters`
(1 = already metric). With `conditioning` (`k` / `kpose`) the calibrated K is
also the K of the output.

Feed-forward models: the input zoom follows the same rule as `mast3r.zoom`;
their cameras have the principal point at the image centre, so with the
calibrated K the input window is centred on the calibrated principal point
(`center_principal_point`) and cropped to the network aspect ratio (square
pixels); their scale is arbitrary, hence the relative voxel; each model's
resize and point filter follow its authors' code.

---

## 8. Camera calibration (robot PC)

`spectra calibrate` estimates `cam2gripper` (camera → flange) from chessboard
views taken in **drag mode** (you move the robot by hand), and optionally the
camera intrinsics, then validates the result on new views. No starting
`cam2gripper` is needed. Code in `spectra/calibration/`, settings in the
`calibration:` section of `configs/default.yaml`; robot (`ip`, `tool`,
`euler_order`) and camera (`type`, `width`, `height`, ...) come from
`acquisition.robot` / `acquisition.camera`. It calibrates the camera of
`acquisition.camera.type`, with its data in `DATA/camera_calibration/`
(RealSense) or `DATA/camera_calibration_gc1020c/` (§3.4).

The result feeds the acquisition directly: with
`acquisition.camera.<type>.T_cam2gripper: null` (default) `spectra acquire`
reads `output/calibration/cam2gripper.txt` in that camera's folder; a 4x4
matrix there pins a specific calibration instead. The RealSense acquires with
its factory intrinsics unless `acquisition.camera.realsense.intrinsics` is set
to `DATA/camera_calibration/output/intrinsics/intrinsics_opencv.json`; the
GC1020C has no factory intrinsics and uses its own
`output/intrinsics/intrinsics_opencv.json` (or the JSON in
`acquisition.camera.gc1020c.intrinsics`).

### 8.1 Procedure

**Before starting:** the active tool on the controller must be
`acquisition.robot.tool` (0 = bare flange); the acquisition checks it and
refuses to start otherwise. The chessboard must **not move** from the first
calibration view to the last validation view.

1. **Calibration views** (~30, `calibration.acquisition.n_calib_target`):
   `uv run spectra calibrate calibration acquire`. Move the robot by hand, frame the
   chessboard, keep still, **ENTER** saves, **q/ESC** quits. Views without the
   chessboard are not saved; re-running continues the numbering. Vary the
   orientation a lot (tilt in all directions + roll around the optical axis).
   With the RealSense the factory intrinsics are saved once in
   `input/calibration/intrinsics_realsense.json`. The exposure settings of
   `calibration.camera` apply to the RealSense only; the GC1020C keeps those of
   `acquisition.camera.gc1020c`.
2. **Intrinsics** — `calibration.intrinsics.source`, used by both hand-eye and
   validation:
   - `realsense`: factory values, nothing to do (RealSense only);
   - `opencv`: `uv run spectra calibrate intrinsics` (target: mean reprojection < ~0.3 px);
   - `file`: a JSON `{"K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "D": [[k1,k2,p1,p2,k3]]}`
     in `calibration.intrinsics.file`. From MATLAB: `K = cameraParams.Intrinsics.K`
     (not the transposed `IntrinsicMatrix`), subtract 1 from cx and cy (MATLAB
     is 1-based), `D = [Radial(1) Radial(2) Tangential(1) Tangential(2) Radial(3)]`
     (k3 = 0 with only 2 radial coefficients).
3. **Hand-eye:** `uv run spectra calibrate calibration calibrate` → `output/calibration/cam2gripper.txt`.
   Views with PnP reprojection error above `calibration.hand_eye.max_reproj_err_px`
   are excluded; the per-view residuals flag rotational outliers. With
   `calibration.hand_eye.refine: true` (default) the closed-form solution is refined
   by minimizing the corner reprojection error over all kept views.
4. **Validation:** `uv run spectra calibrate validation` (acquire ~20 NEW views, then
   validate). Only images and poses are written in `input/validation`; the
   intrinsics are the same as the calibration's, with a warning if they differ
   from `output/calibration/intrinsics_used.json`.

`spectra calibrate` alone runs 1 → 2 (`opencv`) → 3 → 4 in one go.

### 8.2 Metrics

| Step | Metric | Good if |
| --- | --- | --- |
| Intrinsics (`opencv`) | mean reprojection error | < 1 px (sub-pixel) |
| Hand-eye | std chessboard → base (self-check) | a few mm |
| Validation | 3D error mm, metric **Y** | compatible with the task requirements |

- **X** (self-consistency): board pose in base estimated from the validation images.
- **Y** (out-of-sample, stricter): board pose in base estimated from the calibration images.

Intrinsics are tied to the resolution (`acquisition.camera.<type>.width/height`):
images at another resolution are rejected.

---

## 9. Validation

`spectra validate` checks the pipeline against 3D-printed phantoms of known
geometry (protocol: `Protocollo_sperimentale_HSI.docx`): phase 1
(`--modality vision`, the reconstruction, §9.3) and phase 2
(`--modality registration`, HSI → 3D, §9.5). Without `--modality` both run;
a sample with no HSI cube only skips phase 2.

### 9.1 Setup

- The phantom sits in the recess of the cassette; the ArUco markers sit in
  pockets of the cassette at known positions.
- `DATA/validation/` holds the ground truth, in the CAD frame (mm, Z up):

```
DATA/validation/
├── Tabella_marker_cassetta.xlsx   marker id, centre, surface z, rotation, edge (sheet Marker / Info)
├── Target1+Cassetta.stl           cassette + phantom 1 in the recess (Fusion assembly, mm)
└── Target2+Cassetta.stl ...
```

- The bersagli (fiducials) are blind round holes in the phantom: they are
  taken from the STL itself, no extra file (§9.3).

- Samples are named `T<phantom>_P<pose>_R<repetition>` (e.g. `T1_P2_R3`), or
  mapped in `validation.cases` / with `--phantom`.
- Vision runs made before the output frame was fixed (§7.1) are refused: re-run vision.

### 9.2 Commands

```bash
spectra validate --sample T1_P1_R1            # one sample (on Mufasa if mufasa.enabled)
spectra validate --all                        # every case with a vision run, then the summary
spectra validate --all --dry-run              # which cases / vision runs it would take
spectra validate summary                      # every validated sample -> RESULTS/_validation/
spectra full --sample T1_P1_R1 --set 'stages=[vision,validation]'   # reconstruct + validate
```

With `mufasa.enabled: true` the run goes to Mufasa like vision / registration:
`DATA/validation/` is synced, the vision run is taken there (or sent), and
`validation/vision/*` comes back. `--all` is one job on every case whose
vision run is on Mufasa; it brings back each case's `metrics.json` and
`RESULTS/_validation/` (error maps and `.rrd` stay there: run that sample alone
to get them). A failing case (e.g. a vision run made before §7.1) is reported
and skipped. The summary always runs here.

`--all` takes, for each case, the vision run of `--date` if there is one, else
the most recent one.

### 9.3 What it computes

The STL is aligned to the reconstruction in three ways:

| Alignment | How | Measures |
| --- | --- | --- |
| `frame` | same rule as vision on the CAD markers (needs `frame_marker_ids` / `x_axis_marker_ids`) | everything, coordinates compared directly |
| `kabsch` | rigid fit of the CAD marker corners on the reconstructed ones | everything (shape + position + scale) |
| `icp` | kabsch refined by point-to-plane ICP on the phantom region, no scale, only on the reconstruction less steep than `icp.max_slope_deg` (60°: the height-field walls would bias it) | shape only |

For each alignment, in the phantom region (XY box of the STL above the marker
plane + `roi_margin_mm`):

- **accuracy** — reconstruction → STL, signed (+ outside the STL): RMSE, mean, median, p95, % within `thresholds_mm`;
- **completeness** — STL → reconstruction, only on the STL seen by the cameras;
- **Hausdorff p95** — the larger of the two 95th percentiles;
- **height** — signed error per `height_bin_mm` above the marker plane + linear fit.

Marker checks: Kabsch corner residual and leave-one-marker-out error; ICP correction (rotation, shift).

Scale is **kept**: the reconstruction keeps the scale vision set from the ArUco
markers (§7.2), every alignment is rigid, so a scale error shows up in the
metrics. With `scale_from: centers` the markers are the scale reference: their
residuals are no longer an independent check (phantom and bersagli are), and
the model is labelled `<backend>-<variant>-centers` in the summary (and gets
`-zoom<z>` / `-zoomauto` with the MASt3R input zoom, §7.3).

Fiducials (`fiducials` in `metrics.json`, `<alignment>.fiducials.*` in the
summary): the bersagli, found in the STL as blind round holes on flat faces (up
to 5 mm diameter) inside the phantom region, numbered by CAD Y then X; the point
is the centre of the hole mouth. Each one is looked for in the photos of the vision run
(`inputs_exif_canonical/`):

1. expected position from the marker alignment (kabsch), so the id comes from the STL;
2. in each photo where it faces the camera (within `max_view_angle_deg`) and is
   not hidden, the spot (`polarity`: bright = white on black) nearest to the
   projected position, within `search_radius_mm` (at most 45% of the smallest
   spacing between bersagli); its intensity-weighted centre;
3. a ray from the camera through that pixel onto the reconstructed mesh (what
   registration does with an HSI pixel);
4. median over the views, dropping those farther than `outlier_mm`.

Error e_i = measured - T q_CAD (output frame, mm), per alignment (the summary
uses `validation.vision.primary`, default `icp`): norm, along the outward normal
(signed, + outside the STL) and in the surface plane; RMSE / mean / std /
median / max of the norm and mean ± std of |e_x|, |e_y|, |e_z| over the
bersagli found.

**Distances between bersagli** (`fiducials.distances`, no alignment involved):
for every pair of bersagli found, the measured distance d̂_ij = |p_i − p_j|
(`measured_output_frame_mm`) against the CAD one d_ij = |q_i − q_j|:
number of pairs, mean / max of δ_ij = |d̂_ij − d_ij|, scale
κ = Σ d̂·d / Σ d², scale error κ − 1 (%) and its variability leave-one-fiducial-out
(κ without the pairs of each bersaglio). In `metrics.json`, the sheet
"Distanze bersagli" of `metrics.xlsx` and `distances.*` in the summary. `fiducials.png` shows the photo crops (cyan + expected,
green circle used, red circle dropped): check it on the first acquisitions.
The photos are where vision ran (Mufasa): a validation run elsewhere skips this.

Acquisition geometry (`views` in `metrics.json`, `views.*` in the summary): per
view, distance from the phantom, elevation above the marker plane, azimuth and
whether the phantom is in the image; summary: views seeing the phantom,
distance and elevation (mean / min / max), azimuth coverage.

### 9.4 Outputs

```
RESULTS/<dd-mm-yyyy>/<sample>/<model>/validation/vision/
├── metrics.json      every number above + the vision run used
├── metrics.xlsx      the same, readable: Summary (case + metrics per alignment + checks),
│                     Bersagli, Error vs height, Views, Markers, Warnings
├── error_map.ply     phantom region of the mesh coloured by |error| (mm, + error_map.npy)
├── fiducials.png     photo crops around each bersaglio (expected / found)
└── validation.rrd    STL + reconstruction coloured by error, markers, fiducials (Rerun)

RESULTS/_validation/vision_summary.xlsx (+ .json)
    Cases, Descriptive (per model), Per phantom, Tests (Wilcoxon / Friedman + Holm between models)
```

The vision mesh is a height field: vertical walls become slanted strips one
grid step wide, so expect errors of about half the grid step at the walls.

### 9.5 Registration (phase 2)

```bash
spectra validate -m registration --sample T1_P1_R1
spectra validate summary -m registration
```

Inputs and settings are those of the registration stage (`registration:`:
`source`, `mode`, `render`, `detection`; HSI cube in
`DATA/input_registration/<sample>/`, or the LiveView PNG in roi mode). Kept
apart from phase 1: the reference is the marker corners **reconstructed by
vision** (`aruco_markers_3d.json`), not the CAD.

- **TRE, leave-one-marker-out:** for each marker seen in both, the homography
  HSI → render is fitted on the other markers (at least `min_fit_markers`) and
  evaluated on the 4 corners of the one left out;
- **2D reprojection:** in HSI px (render corners mapped back by H⁻¹) and in mm
  (the render is metric);
- **3D:** HSI corner → H → render → (X, Y, Z) on the surface (`lookup`) vs
  the JSON corner: norm, in plane (xy), depth (z);
- **FRE:** the same with the homography fitted on all markers (what the
  registration stage reports);
- **checks:** mean 3D error < `thresholds.tre_mm` (1.5 mm), for the marker TRE
  and for the bersagli against their RGB reference; the reprojection in px is
  reported, not checked.

The 3D lookup (`validation.registration.lookup`, and `registration.lookup` for
the registration stage itself: spectral point cloud and region mapping) is
**bilinear** by default; the registration stage no longer picks the method
with the lower marker error (both errors stay in its Excel report).

**Bersagli — the error above the marker plane (parallax).** The markers lie at
z = 0, where the homography is exact: they cannot see the parallax of the HSI
camera (a point at height h lands h·tan θ away). The bersagli of the phantom
(holes of the STL, at known heights) can (`validation.registration.targets`,
`spectra/validation/targets.py`):

- **primary reference (`targets.rgb`):** where the vision validation of the
  same run measured each bersaglio in the RGB views
  (`validation/vision/metrics.json`, `measured_output_frame_mm`). Error =
  registered (homography on all markers + 3D lookup) − RGB reference: 3D, |xy|,
  |z| (mean, std, max) and the regression |e_xy| = a + b·h (h = height of the
  reference; a, b, r). Without the vision validation of that run the bersagli
  are **not validated** (clear error, check failed): no fallback on the CAD.
  Run `spectra validate -m vision` first;
- **secondary reference (CAD):** the hole mouths moved to the output frame by
  Kabsch of the CAD marker corners (table) on the reconstructed ones — same
  reference as the TRE; only holes facing up within `max_axis_tilt_deg`; the
  blocks below (errors, parallax, camera model, height fit, corrected, PnP) use it;
- **found in the HSI image** around the predicted pixel (pass 1: plane
  homography; pass 2: with the fitted camera), search radius capped at 45% of
  the distance, in the image, to the nearest other bersaglio;
- **errors** with the homography fitted on all markers (bersagli are not in the
  fit): registered (H + 3D lookup) − truth, 3D / xy / z, and the pure
  **parallax** |H(uv) on z = 0 − truth| in xy;
- **camera model:** the lines H(uv) → truth all go through the HSI camera:
  their intersection (perspective, ≥ 4 bersagli) or one direction
  (orthographic, xy shift = s·h); plus the error-vs-height fit
  (slope = tan of the view angle, intercept = homography / detection floor);
- **corrected (leave-one-out):** the camera ray, fitted on the *other*
  bersagli, cast on `surface_mesh.ply` instead of the vertical lookup;

```
RESULTS/<dd-mm-yyyy>/<sample>/<model>/validation/registration/
├── metrics.json      TRE / FRE summaries, per marker, per corner, bersagli (targets), checks
└── overlay.png       detected corners (green) vs hold-out predictions (red);
                      bersagli: predicted pixel (cyan x), spot found (yellow o)
RESULTS/_validation/registration_summary.xlsx (+ .json)
    TRE (3D, xy, |z|: mean / std / max), bersagli vs RGB (same + a, b, r), CAD blocks, checks
RESULTS/_validation/paper_tables.xlsx (+ .json)   `spectra validate summary` (both modalities)
    one row per phantom (run of --date, else the newest; model vision.backend) + mean / std:
    reconstruction (RMSE, |X| |Y| |Z|, max, δ mean, κ − 1), bersagli vs RGB, marker TRE
```

`validation/registration/` also gets a copy of the registration stage's Excel
reports (`<sample>_registration_errors.xlsx`,
`<sample>_sweep_resolution_summary.xlsx`); the originals stay in
`registration/`.

### 9.6 Timing

Every `spectra full` (and every job sent to Mufasa) records how long each phase
and sub-phase took, in `RESULTS/<dd-mm-yyyy>/<sample>/<model>/validation/timing/`:

| Phase | Sub-phases | Where |
| --- | --- | --- |
| check Mufasa | | this PC |
| acquisition | init, bootstrap, planning + setup, execution per layer, return, dataset check | this PC |
| upload to Mufasa + submit | connect, every sync, checksum, sbatch | this PC |
| SLURM queue, SLURM job | stages vs job overhead (environment, model loading) | Mufasa (sacct) |
| vision | the steps of `vision/timings.json` | Mufasa / this PC |
| registration | renders, every sweep pair, best-pair re-run (single/roi: render, registration + export) | Mufasa / this PC |
| validation | per modality | Mufasa / this PC |
| download to this PC | | this PC |

`timing_local.json` (this PC) + `timing_job.json` (where the stages ran) are
merged into `timing.xlsx`: *Summary* (total wall clock, every phase with start,
end, duration, % of the total) and *Sub-phases*. Phases overlap (the SLURM job
contains vision, registration and validation); the total is the wall clock
from the first start to the last end. The SLURM times come from `sacct`, in
Mufasa's clock.
