"""Typed configuration schema for the ArUco-stabilized reconstruction pipeline.

Configuration is stored as YAML on disk and round-tripped through pydantic v2
models so that CLI overrides, TUI edits, and API callers all see a single
validated object.

Typical usage::

    from spectra.config import load_config, ReconstructionConfig

    cfg = load_config("configs/default.yaml")
    cfg = cfg.with_overrides({"aruco.min_views_per_marker": 3})

The reconstruction model is chosen with ``backend`` (e.g. ``backend: mast3r``);
each model has its OWN section (``mast3r:``, ...) with everything it needs
(input size, zoom, thresholds, fusion). Switching model = changing ``backend``;
the other sections stay in the YAML and are ignored. The rest of the pipeline
(ArUco, alignment, surface, outputs) does not depend on the model. Optional
``pose_dir`` and ``camera_params_dir`` are supported when available.

CLI overrides use dotted paths, e.g. ``--set aruco.min_views_per_marker=3``.
Marker lengths are in **millimetres**; ``ArucoConfig.marker_edge_length_m``
remains available as a read-only property for the metric internals.

The marker edge length is set in ONE place only: ``vision.aruco.marker_edge_length_mm``
in ``configs/default.yaml`` (:data:`DEFAULT_CONFIG_PATH`). Every other YAML
(legacy vision-only configs, the TUI, other unified configs) must not set it and
gets it from there; the CLI rejects it in ``--set``.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, List, Literal, Mapping, MutableMapping, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .aruco import ARUCO_DICTIONARIES
from .backends.registry import BACKENDS, DEFAULT_BACKEND

#: The ONLY file the ArUco marker edge length is read from
#: (``vision.aruco.marker_edge_length_mm``): the repo's configs/default.yaml, or
#: the file named by $SPECTRA_DEFAULT_CONFIG. The latter is set by the SLURM jobs
#: of acquisition/remote.py, so each run uses the config it was submitted with
#: (copied from the robot PC) instead of the one in the cluster repo.
DEFAULT_CONFIG_PATH = Path(
    os.environ.get("SPECTRA_DEFAULT_CONFIG")
    or Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
).expanduser().resolve()


def marker_edge_length_mm_from_default_config() -> float:
    """``vision.aruco.marker_edge_length_mm`` from :data:`DEFAULT_CONFIG_PATH`."""
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    value = ((data.get("vision") or {}).get("aruco") or {}).get("marker_edge_length_mm")
    if value is None:
        raise ValueError(
            f"{DEFAULT_CONFIG_PATH} must set vision.aruco.marker_edge_length_mm "
            "(the single source of the ArUco marker edge length, in mm)."
        )
    return float(value)


def with_default_marker_edge(vision_data: dict, source: str) -> dict:
    """Fill ``aruco.marker_edge_length_mm`` of a vision config dict from
    :data:`DEFAULT_CONFIG_PATH`; a value already present is rejected."""
    vision_data = dict(vision_data or {})
    aruco = dict(vision_data.get("aruco") or {})
    if aruco.get("marker_edge_length_mm") is not None:
        raise ValueError(
            f"{source}: aruco.marker_edge_length_mm cannot be set here. It is set only "
            f"in {DEFAULT_CONFIG_PATH} (vision.aruco.marker_edge_length_mm)."
        )
    aruco["marker_edge_length_mm"] = marker_edge_length_mm_from_default_config()
    vision_data["aruco"] = aruco
    return vision_data



class InputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rgb_dir: Optional[Path] = Field(
        default=None,
        description=(
            "Folder containing input images (jpg/png). When None, the "
            "orchestrator derives it from sample_name: "
            "DATA/input_vision/<sample>[_<device>]/rgb — falling back to the "
            "sample folder itself if it holds the images directly."
        ),
    )
    pose_dir: Path | None = Field(
        default=None,
        description=(
            "Optional folder with pose_*.txt files (one per image, 6 floats "
            "[X Y Z Roll Pitch Yaw]). When None, runs in RGB-only mode."
        ),
    )
    camera_params_dir: Path | None = Field(
        default=None,
        description=(
            "Optional folder with intrinsics.npy and camera2ee.npy. When "
            "None, the back-end estimates intrinsics."
        ),
    )
    undistort: bool = Field(
        default=True,
        description=(
            "Remap the input images to an ideal pinhole camera with the same K "
            "before anything else (camera_parameters/intrinsics.npy + "
            "distortions.npy; model from intrinsics_source.json: OpenCV for a "
            "calibration, inverse Brown-Conrady for the RealSense factory "
            "intrinsics). Skipped, with a message, without those files."
        ),
    )


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: Optional[Path] = Field(default=None, description="Root folder for all runs.")
    run_name: str | None = Field(
        default=None,
        description="Optional subfolder name. If None, a timestamp is used.",
    )
    update_most_recent_symlink: bool = Field(
        default=True,
        description="Create/refresh a 'most-recent' symlink inside `root` after each run.",
    )
    overwrite_existing_run: bool = Field(
        default=True,
        description=(
            "If true, an existing `root/run_name` folder is deleted and rebuilt "
            "instead of being suffixed `_01`, `_02`, ... Keeps a second run on "
            "the same day from stranding its outputs where the next stage "
            "will not look for them."
        ),
    )
    clean_sfm_cache: bool = Field(
        default=True,
        description=(
            "Delete the back-end's intermediate cache folders (MASt3R-SfM: "
            "`.mast3r_sfm_cache/` under `root`) once the run finishes. They are "
            "large and never read again."
        ),
    )


class ArucoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dictionary: str = Field(
        default="4x4_50",
        description=(
            "OpenCV ArUco dictionary name. Case-insensitive on input "
            "('4X4_50' and '4x4_50' both work) and normalized to lowercase. "
            "Registration inherits this value."
        ),
    )
    marker_edge_length_mm: float = Field(
        ...,
        gt=0.0,
        description=(
            "Physical edge length of a single ArUco marker, in MILLIMETRES. "
            "No default: set ONLY in configs/default.yaml "
            "(vision.aruco.marker_edge_length_mm); every other config gets it "
            "from there and registration always uses it. This value sets the "
            "metric scale of the entire reconstruction, so measure it carefully."
        ),
    )
    frame_marker_ids: Optional[List[int]] = Field(
        default=None,
        description=(
            "Output-frame origin = centroid of the corners of these markers "
            "(fixed list, so the origin does not depend on which markers a run "
            "reconstructs; missing ones are reported). null = every "
            "reconstructed corner."
        ),
    )
    x_axis_marker_ids: Optional[List[int]] = Field(
        default=None,
        description=(
            "Two marker IDs [A, B]: output +X goes from the centre of A to the "
            "centre of B, projected on the marker plane. Pick two markers far "
            "apart. null = dominant in-plane direction of the corners (not "
            "fixed between runs). Z always points towards the cameras; Y = Z x X."
        ),
    )
    min_views_per_marker: int = Field(
        default=2,
        ge=2,
        description="Skip markers that are seen in fewer than this many views.",
    )
    align_to_aruco: bool = Field(
        default=True,
        description=(
            "Enable ArUco-based Sim3 alignment after the back-end. When "
            "disabled, the reconstruction keeps its native frame."
        ),
    )
    max_sim3_scale_deviation_when_poses_known: float = Field(
        default=0.05,
        ge=0.0,
        description=(
            "Only when the backend reconstructed with the robot poses + GT "
            "intrinsics (pipeline_variant 'dense' with pose files): the frame is "
            "already metric, the Sim3 keeps scale 1 and a warning is printed if "
            "the ArUco scale deviates from 1.0 by more than this fraction. With "
            "'sfm' (poses not used) the ArUco scale is always applied. "
            "0.05 means '5% tolerance'."
        ),
    )
    scale_from: Literal["markers", "centers"] = Field(
        default="markers",
        description=(
            "How the metric scale is set when the backend frame is not metric "
            "(sfm). 'markers': from the edge of each marker "
            "(marker_edge_length_mm, ~10 mm). 'centers': from the distances "
            "between the marker centres, fitted on the cassette table "
            "(centers_table): baselines of ~50 mm, independent of the edge "
            "length. With the robot poses (dense) the frame is already metric: "
            "the scale is only computed and checked."
        ),
    )
    centers_table: Optional[Path] = Field(
        default=None,
        description=(
            "Marker table used by scale_from 'centers' (xlsx, sheet 'Marker', "
            "CAD mm; the same file as validation.fixture_table). null = "
            "<data_root>/validation/<validation.fixture_table>, filled in from "
            "the dataset layout."
        ),
    )
    detection_draw_scale: float = Field(
        default=2.0,
        gt=0.0,
        description="Thickness/size multiplier for annotation drawings.",
    )
    # Joint marker+camera bundle adjustment. Enforces rigid-square ArUco corners
    # (known edge length) and refines per-view camera poses so every detected
    # 2D corner reprojects to the stable 3D corner. Refined poses + scale are
    # propagated to the back-end's point maps (per-view) and the fused cloud is
    # regenerated, keeping the cloud, cameras, and markers mutually consistent.
    bundle_adjustment: bool = Field(
        default=True,
        description=(
            "Replace independent DLT triangulation with joint bundle "
            "adjustment over (marker 6-DoF, camera SE(3), metric scale). "
            "Required for ArUco 3D stability across views."
        ),
    )
    ba_max_iters: int = Field(
        default=300,
        ge=1,
        description="Max Adam iterations for the marker+camera bundle adjustment.",
    )
    ba_lr: float = Field(
        default=5e-3,
        gt=0.0,
        description="Adam learning rate for the marker+camera bundle adjustment.",
    )
    ba_huber_delta_px: float = Field(
        default=2.0,
        gt=0.0,
        description="Huber threshold on per-corner reprojection error, in pixels.",
    )
    ba_cam_prior_sigma_m: float = Field(
        default=0.10,
        gt=0.0,
        description=(
            "Soft Gaussian prior on per-view camera-center displacement "
            "(meters). Keeps the BA anchored to the back-end's initial poses "
            "when marker coverage is sparse; set larger if back-end poses are "
            "expected to be far off."
        ),
    )
    ba_cam_prior_sigma_deg: float = Field(
        default=5.0,
        gt=0.0,
        description=(
            "Soft Gaussian prior on per-view camera rotation delta "
            "(degrees). Same role as `ba_cam_prior_sigma_m` for rotations."
        ),
    )
    # Drop outlier views after alignment using per-image marker reprojection RMSE.
    reject_views_by_alignment_error: bool = Field(
        default=False,
        description=(
            "After ArUco alignment, remove any view whose per-view corner "
            "reprojection RMSE exceeds `max_view_alignment_reproj_rmse_px`. "
            "The fused cloud, surface, saved poses, and Rerun cameras are "
            "rebuilt on kept views only (original indices recorded in metadata)."
        ),
    )
    max_view_alignment_reproj_rmse_px: float = Field(
        default=15.0,
        gt=0.0,
        description=(
            "Per-view RMSE threshold (pixels) for `reject_views_by_alignment_error`. "
            "Only views with at least one marker observation get a finite RMSE."
        ),
    )
    min_kept_views: int = Field(
        default=2,
        ge=2,
        description=(
            "Minimum number of views to keep; if rejection would go below this, "
            "all views are kept and a warning is printed."
        ),
    )
    reject_views_with_no_markers: bool = Field(
        default=False,
        description=(
            "When true, also reject views with no ArUco detections (RMSE undefined). "
            "Default false: those views still contribute dense geometry."
        ),
    )

    @field_validator("dictionary")
    @classmethod
    def _validate_dictionary(cls, value: str) -> str:
        """Accept any capitalization; normalize to the canonical lowercase name."""
        normalized = str(value).strip().lower()
        if normalized not in ARUCO_DICTIONARIES:
            raise ValueError(
                f"Unknown ArUco dictionary {value!r}; "
                f"valid options: {sorted(ARUCO_DICTIONARIES.keys())}"
            )
        return normalized

    @model_validator(mode="after")
    def _check_frame_ids(self) -> "ArucoConfig":
        ids = self.x_axis_marker_ids
        if ids is not None:
            if len(ids) != 2 or ids[0] == ids[1]:
                raise ValueError(f"aruco.x_axis_marker_ids must be two different IDs, got {ids}")
        if self.frame_marker_ids is not None and len(set(self.frame_marker_ids)) != len(self.frame_marker_ids):
            raise ValueError(f"aruco.frame_marker_ids has duplicates: {self.frame_marker_ids}")
        return self

    @property
    def marker_edge_length_m(self) -> float:
        """Marker edge length in metres — the unit the 3D pipeline works in."""
        return self.marker_edge_length_mm / 1000.0


class SurfaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grid_step: float = Field(
        default=0.0,
        ge=0.0,
        description="Height-field grid step in output units (<=0 = auto).",
    )
    fill_iters: int = Field(default=2, ge=0)
    smooth_iters: int = Field(default=1, ge=0)
    min_neighbors: int = Field(default=3, ge=1, le=9)
    max_resolution: int = Field(default=2048, ge=64)


class Mast3rConfig(BaseModel):
    """``vision.mast3r``: everything the MASt3R back-end needs (read only by
    ``backends/mast3r_backend.py``)."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(
        default="naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
    )
    pipeline_variant: Literal["dense", "sfm"] = Field(
        default="sfm",
        description=(
            "'dense' uses the DUSt3R modular global alignment path. "
            "'sfm' runs MASt3R-SfM (make_pairs + sparse_global_alignment)."
        ),
    )
    scene_graph: str = Field(
        default="auto",
        description=(
            "MASt3R-SfM scene graph. 'auto' picks 'complete' for <40 images, "
            "else 'swin-5'. Explicit examples: 'complete', 'swin-5', "
            "'logwin-3', 'retrieval-20-1'."
        ),
    )
    retrieval_model: str | None = Field(
        default=None,
        description=(
            "Optional retrieval checkpoint for retrieval-based MASt3R-SfM "
            "pairing; required when scene_graph contains 'retrieval'."
        ),
    )
    sfm_subsample: int = Field(default=4, ge=1)
    sfm_lr1: float = Field(default=0.07, gt=0.0)
    sfm_niter1: int = Field(default=300, ge=0)
    sfm_lr2: float = Field(default=0.01, gt=0.0)
    sfm_niter2: int = Field(default=300, ge=0)
    sfm_opt_depth: bool = Field(default=True)
    sfm_shared_intrinsics: bool = Field(default=True)
    sfm_matching_conf_thr: float = Field(default=5.0, ge=0.0)
    sfm_min_conf_thr: float = Field(default=1.5, ge=0.0)
    sfm_clean_depth: bool = Field(default=True)
    image_size: int = Field(default=512, ge=64)
    zoom: float | Literal["auto"] = Field(
        default=1.0,
        description=(
            "MASt3R input zoom: MASt3R gets the central 1/zoom of every image "
            "(the same window for all, resized to image_size) instead of the "
            "whole image: zoom x more pixels on the sample, same network size "
            "and time. 1 = whole image (off). 'auto' = the largest zoom "
            "(<= zoom_max) whose window keeps every detected ArUco corner, "
            "with zoom_margin. ArUco detection and colours use the whole "
            "images; intrinsics and outputs are in the original pixels."
        ),
    )
    zoom_max: float = Field(
        default=2.5,
        ge=1.0,
        description=(
            "Upper bound of zoom 'auto'. 2.5 = one network pixel per image "
            "pixel for 1280-px images at image_size 512: beyond, the window is "
            "only upsampled."
        ),
    )
    zoom_margin: float = Field(
        default=0.9,
        ge=0.0,
        description=(
            "Zoom 'auto' (and the check of a fixed zoom): the window half-size "
            "must be >= (1 + zoom_margin) x the distance of the farthest "
            "detected marker corner from the image centre. The sample, taller "
            "than the markers, reaches farther in oblique close views (up to "
            "~1.9x on the T1 phantom at ~107 mm)."
        ),
    )

    @field_validator("zoom")
    @classmethod
    def _check_zoom(cls, value):
        if value != "auto" and float(value) < 1.0:
            raise ValueError(f"mast3r.zoom must be >= 1 (1 = whole image) or 'auto', got {value!r}")
        return value

    neighbor_window: int = Field(default=2, ge=1)
    desc_conf_thr: float = Field(default=0.1, ge=0.0)
    dense_conf_thr: float = Field(default=12.0, ge=0.0)
    voxel_size: float = Field(default=0.0015, ge=0.0)
    max_points: int = Field(default=2_000_000, ge=1)
    pixel_tol: float = Field(default=1.5, ge=0.0)
    max_matches_per_pair: int = Field(default=50_000, ge=1)
    pose_refine_iters: int = Field(default=1, ge=0)
    pose_refine_lr: float = Field(default=0.0, ge=0.0)
    pose_refine_lr_min: float = Field(default=1e-5, ge=0.0)
    pose_prior_sigma_deg: float = Field(default=1.0, gt=0.0)
    pose_prior_sigma_m: float = Field(default=0.01, gt=0.0)
    pose_prior_weight: float = Field(default=0.06, ge=0.0)
    pose_refine_max_drot_deg: float = Field(default=8.0, ge=0.0)
    pose_refine_max_dt_m: float = Field(default=0.06, ge=0.0)
    dense_refine_iters: int = Field(default=1, ge=0)
    dense_refine_lr: float = Field(default=0.0, ge=0.0)
    confidence_percentile: float = Field(default=99.0, ge=0.0, le=100.0)


class FeedForwardConfig(BaseModel):
    """Fields shared by the sections of the feed-forward models (vggt_omega,
    pi3, da3, mapanything, and the pairwise dust3r, pow3r): same input zoom as MASt3R, principal
    point centring, fusion relative to the model's (arbitrary) scale."""

    model_config = ConfigDict(extra="forbid")

    zoom: float | Literal["auto"] = Field(
        default=1.0,
        description=(
            "Input zoom, as vision.mast3r.zoom: the model gets the central 1/zoom "
            "of every image (same window for all, sized on the ArUco detections "
            "with 'auto'), then its own resize. 1 = whole image."
        ),
    )
    zoom_max: float = Field(default=2.5, ge=1.0)
    zoom_margin: float = Field(default=0.9, ge=0.0)
    center_principal_point: bool = Field(
        default=True,
        description=(
            "Centre the input window on the calibrated principal point (when "
            "camera_parameters/intrinsics.npy exists): these models' cameras "
            "have it at the image centre. A few pixels of border are lost."
        ),
    )
    voxel_size_rel: float = Field(
        default=0.0, ge=0.0,
        description=(
            "Fusion voxel as a fraction of the median depth (the model's scale is "
            "arbitrary): 0.006 ~ 1.2 mm at 200 mm. 0 = no voxel fusion (every valid "
            "pixel: the surface grid is at pixel spacing, a coarser cloud leaves it with holes)."
        ),
    )
    max_points: int = Field(default=10_000_000, ge=1)
    confidence_percentile: float = Field(
        default=99.0, ge=0.0, le=100.0, description="Rerun colour map of the confidence.")

    @field_validator("zoom")
    @classmethod
    def _check_zoom(cls, value):
        if value != "auto" and float(value) < 1.0:
            raise ValueError(f"zoom must be >= 1 (1 = whole image) or 'auto', got {value!r}")
        return value


class VggtOmegaConfig(FeedForwardConfig):
    """``vision.vggt_omega``: everything the VGGT-Omega back-end needs (read
    only by ``backends/vggt_omega_backend.py``). Feed-forward on all the views
    at once; no robot poses or intrinsics in input."""

    variant: Literal["512", "416"] = Field(
        default="512",
        description=(
            "Released checkpoint: '512' = vggt_omega_1b_512.pt (authors: for "
            "in-the-wild use), '416' = vggt_omega_1b_416_reproduce.pt (authors: "
            "the reference for benchmarks). Sets the input resolution too. It is "
            "part of the results folder name (vggt_omega-512 / vggt_omega-416)."
        ),
    )
    checkpoint: Optional[str] = Field(
        default=None,
        description=(
            "null = the variant's checkpoint from the (gated) Hugging Face repo "
            "facebook/VGGT-Omega, cached in HF_HOME. Or a local .pt path, or "
            "'<hf user>/<hf repo>/<file>'."
        ),
    )
    image_resolution: Optional[int] = Field(
        default=None, ge=16,
        description="Input resolution (multiple of 16); null = the variant's (512 / 416).",
    )
    resize_mode: Literal["balanced", "max_size"] = Field(
        default="balanced",
        description=(
            "The model's resize: 'balanced' ~ image_resolution^2 pixels (e.g. "
            "624x416 for 3:2 at 512); 'max_size' = long side image_resolution "
            "(fewer pixels, less memory)."
        ),
    )
    conf_percentile: float = Field(
        default=20.0, ge=0.0, lt=100.0,
        description="Points below this percentile of the depth confidence are dropped (authors' demo: 20).",
    )
    filter_depth_edges: bool = Field(
        default=True, description="Drop points at depth discontinuities (flying points), as the authors' demo.",
    )
    depth_edge_rtol: float = Field(default=0.03, gt=0.0)
    autocast: bool = Field(default=True, description="bf16/fp16 autocast of the backbone on CUDA (as released).")


class Pi3Config(FeedForwardConfig):
    """``vision.pi3``: Pi3 / Pi3X (read only by ``backends/pi3_backend.py``).
    Pi3X can be conditioned on the calibrated intrinsics and the robot poses."""

    variant: Literal["x", "base"] = Field(
        default="x",
        description="'x' = Pi3X (yyfz233/Pi3X, authors' recommendation), 'base' = original Pi3 (yyfz233/Pi3).",
    )
    conditioning: Literal["none", "k", "kpose"] = Field(
        default="none",
        description=(
            "Pi3X only. 'k' = calibrated intrinsics in input, 'kpose' = + robot "
            "camera poses. Part of the results folder name (pi3-x-kpose)."
        ),
    )
    checkpoint: Optional[str] = Field(
        default=None, description="null = the variant's Hugging Face repo; or a local folder / .safetensors.")
    pixel_limit: int = Field(
        default=255000, ge=14 * 14,
        description="Input pixels (authors' loader: 255000, sides multiple of 14).")
    conf_threshold: float = Field(
        default=0.1, ge=0.0, lt=1.0,
        description="Points with sigmoid(confidence) below it are dropped (authors' example: 0.1).")
    filter_depth_edges: bool = Field(default=True, description="Drop flying points at depth edges.")
    depth_edge_rtol: float = Field(default=0.03, gt=0.0)


class Da3Config(FeedForwardConfig):
    """``vision.da3``: Depth Anything 3 (read only by ``backends/da3_backend.py``).
    It can be conditioned on the calibrated intrinsics + robot poses together."""

    variant: Literal["nested-giant-large-1.1", "giant-1.1", "large-1.1"] = Field(
        default="nested-giant-large-1.1",
        description=(
            "Checkpoint depth-anything/DA3<VARIANT> (CC BY-NC 4.0): 'nested-giant-"
            "large-1.1' (any-view giant + metric depth, the authors' strongest), "
            "'giant-1.1', 'large-1.1'."
        ),
    )
    conditioning: Literal["none", "kpose"] = Field(
        default="none",
        description=(
            "'kpose' = calibrated intrinsics + robot poses in input; the output is "
            "then in the robot frame at the robot scale (authors' "
            "align_to_input_ext_scale)."
        ),
    )
    checkpoint: Optional[str] = Field(default=None, description="null = the variant's Hugging Face repo; or a local folder.")
    process_res: int = Field(default=504, ge=14, description="Long side of the input (authors: 504); sides multiple of 14.")
    ref_view_strategy: Literal["saddle_balanced", "saddle_sim_range", "first", "middle"] = Field(
        default="saddle_balanced", description="Reference view selection (authors' default).")
    use_ray_pose: bool = Field(default=False, description="Cameras from the ray head instead of the camera decoder.")
    conf_percentile: float = Field(
        default=40.0, ge=0.0, lt=100.0,
        description="Points below this percentile of the confidence are dropped (authors' export: 40).")
    filter_depth_edges: bool = Field(default=True, description="Drop flying points at depth edges.")
    depth_edge_rtol: float = Field(default=0.03, gt=0.0)


class MapAnythingConfig(FeedForwardConfig):
    """``vision.mapanything``: MapAnything (read only by
    ``backends/mapanything_backend.py``). It can be conditioned on the
    calibrated intrinsics and the robot poses."""

    variant: Literal["nc", "apache"] = Field(
        default="nc",
        description=(
            "'nc' = facebook/map-anything (CC BY-NC 4.0), 'apache' = "
            "facebook/map-anything-apache (Apache 2.0, trained on less data)."
        ),
    )
    conditioning: Literal["none", "k", "kpose"] = Field(
        default="none",
        description="'k' = calibrated intrinsics in input, 'kpose' = + robot poses (metric).",
    )
    checkpoint: Optional[str] = Field(default=None, description="null = the variant's Hugging Face repo; or a local folder.")
    resolution_set: Literal[518, 512, 504] = Field(
        default=518, description="Authors' fixed resolutions per aspect ratio (518: 4:3 -> 518x392).")
    mask_edges: bool = Field(default=True, description="Authors' edge mask (normals + depth).")
    apply_confidence_mask: bool = Field(default=False, description="Authors' confidence mask (default off).")
    conf_percentile: float = Field(
        default=10.0, ge=0.0, lt=100.0, description="With apply_confidence_mask: percentile dropped (authors: 10).")
    use_amp: bool = Field(default=True, description="bf16 inference (authors' recommendation).")


class RerunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    live_viewer: bool = Field(
        default=False,
        description=(
            "Stream to a running Rerun viewer on grpc_port (and to the .rrd if save_rrd). "
            "False = record only to the .rrd file: no network, safe on SLURM."
        ),
    )
    grpc_port: int = Field(default=9876, ge=1, le=65535)
    no_wait: bool = Field(
        default=False,
        description="Do not block on user input after logging (only used with live_viewer in a terminal).",
    )
    log_cloud_rgb: bool = Field(default=True, description="Log fused RGB cloud under /points.")
    log_cloud_confidence: bool = Field(
        default=True,
        description="Log confidence-colored cloud under /points_confidence.",
    )
    log_cameras: bool = Field(default=True, description="Log camera transforms + pinhole models.")
    log_camera_aruco_images: bool = Field(
        default=True,
        description="Log per-camera ArUco-annotated images under /cameras/*/image/aruco.",
    )
    log_camera_confidence_images: bool = Field(
        default=True,
        description="Log per-camera confidence images under /cameras/*/image/confidence.",
    )
    log_aruco_3d: bool = Field(default=True, description="Log aligned 3D ArUco markers and plane.")
    log_surface_mesh: bool = Field(default=True, description="Log reconstructed mesh under /surface/mesh.")
    log_surface_cloud_open3d_web: bool = Field(
        default=False,
        description=(
            "Also open the reconstructed surface point cloud in Open3D's web visualizer "
            "(uses `open3d.visualization.draw`)."
        ),
    )
    open3d_web_visualizer_port: int = Field(
        default=8888,
        ge=1,
        le=65535,
        description=(
            "Port for the Open3D web visualizer when enabled. Applied by setting the "
            "`WEBRTC_PORT` environment variable before `open3d.visualization.draw`."
        ),
    )
    open3d_web_show_ui: bool = Field(
        default=True,
        description="Whether to show Open3D's UI controls in the web visualizer.",
    )
    pointcloud_resample_factor: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="Fraction of cloud points to log to Rerun (1.0 logs all points).",
    )
    save_rrd: bool = Field(
        default=True,
        description="If true, stream the recording to a .rrd file (usually under the run’s rerun/ folder).",
    )
    save_rbl: bool = Field(
        default=True,
        description="If true, save the viewer layout blueprint as .rbl next to the .rrd (requires rerun-sdk with Blueprint.save).",
    )
    rerun_subdir: str = Field(
        default="rerun",
        description="Subfolder under the run output for .rrd and .rbl when saving.",
    )
    rrd_basename: str = Field(
        default="spectra.rrd",
        description="Rerun recording file name; should end in .rrd.",
    )
    rbl_basename: str = Field(
        default="spectra.rbl",
        description="Rerun blueprint file name; should end in .rbl.",
    )


class PairwiseConfig(FeedForwardConfig):
    """Fields shared by the pairwise models + DUSt3R global alignment (dust3r,
    pow3r): pairs of the scene graph, one network pass per ordered pair, then
    the authors' global alignment (PointCloudOptimizer) of all the pair maps."""

    conditioning: Literal["none", "k", "kpose"] = Field(
        default="none",
        description=(
            "'k' = calibrated intrinsics, 'kpose' = + robot camera poses. Part of "
            "the results folder name (e.g. dust3r-512_dpt-kpose)."
        ),
    )
    scene_graph: str = Field(
        default="auto",
        description=(
            "Image pairs (dust3r make_pairs): 'complete', 'swin-<k>', 'logwin-<k>', "
            "'oneref-<i>'. 'auto' = complete up to auto_complete_max_views, else swin-5. "
            "The global alignment memory grows with the number of pairs."
        ),
    )
    auto_complete_max_views: int = Field(default=25, ge=2)
    batch_size: int = Field(default=4, ge=1, description="Pairs per network pass.")
    ga_niter: int = Field(default=300, ge=0, description="Global alignment iterations (authors' demo: 300).")
    ga_lr: float = Field(default=0.01, gt=0.0, description="Global alignment learning rate (authors' demo: 0.01).")
    ga_schedule: Literal["linear", "cosine"] = Field(default="linear", description="Authors' demo: linear.")
    min_conf_thr: float = Field(
        default=3.0, ge=0.0, description="Points below this confidence are dropped (authors' demo: 3).")
    clean_depth: bool = Field(
        default=True, description="Authors' clean_pointcloud: drop points occluded in other views.")


class Dust3rConfig(PairwiseConfig):
    """``vision.dust3r``: DUSt3R (read only by ``backends/dust3r_backend.py``).
    Code: the dust3r clone inside mast3r/ (same environment as MASt3R)."""

    variant: Literal["512_dpt", "512_linear", "224_linear"] = Field(
        default="512_dpt",
        description=(
            "Checkpoint naver/DUSt3R_ViTLarge_BaseDecoder_<variant> (CC BY-NC-SA 4.0): "
            "'512_dpt' (DPT head at 512, the authors' best), '512_linear', '224_linear'."
        ),
    )
    checkpoint: Optional[str] = Field(
        default=None, description="null = the variant's Hugging Face repo; or a local .pth / folder.")


class Pow3rConfig(PairwiseConfig):
    """``vision.pow3r``: Pow3R (read only by ``backends/pow3r_backend.py``). A
    DUSt3R-like pairwise network that also takes the intrinsics and the
    relative pose of each pair. Code: clone github.com/naver/pow3r in pow3r/."""

    checkpoint: Optional[str] = Field(
        default=None,
        description="null = pow3r/checkpoints/Pow3R_ViTLarge_BaseDecoder_512_linear.pth (the released one).",
    )
    fix_rays: Literal["full", "rays", "off"] = Field(
        default="full",
        description=(
            "Authors' demo 'full': with the intrinsics in input, the points lie on the "
            "calibrated rays and the second view is re-expressed through its own map "
            "(and the relative pose with 'kpose'). 'rays': only the rays. 'off': raw output."
        ),
    )


class ColmapConfig(BaseModel):
    """``vision.colmap``: classic COLMAP SfM + MVS through pycolmap (read only
    by ``backends/colmap_backend.py``). SIFT, exhaustive matching, incremental
    mapping (or triangulation on the robot poses), PatchMatch stereo (CUDA)."""

    model_config = ConfigDict(extra="forbid")

    conditioning: Literal["none", "k", "kpose"] = Field(
        default="none",
        description=(
            "'none' = shared pinhole camera estimated by COLMAP; 'k' = calibrated "
            "intrinsics, fixed; 'kpose' = + robot poses, points triangulated on them "
            "(no mapping). Part of the results folder name (colmap-k, ...)."
        ),
    )
    max_image_size: int = Field(
        default=-1, description="Long side for features and PatchMatch (-1 = full resolution).")
    max_num_features: int = Field(default=8192, ge=100, description="SIFT features per image (COLMAP default).")
    guided_matching: bool = Field(default=False, description="COLMAP guided matching (slower, more matches).")
    patch_match_window_radius: int = Field(default=5, ge=1, description="COLMAP default 5.")
    patch_match_num_iterations: int = Field(default=5, ge=1, description="COLMAP default 5.")
    min_consistent_views: int = Field(
        default=2, ge=0,
        description="PatchMatch filter_min_num_consistent: a depth pixel is kept when "
                    "consistent with at least this many other views (COLMAP default: 2).")
    # --- PatchMatch, more options (COLMAP defaults) ------------------------
    patch_match_window_step: int = Field(
        default=1, ge=1, description="Pixel step inside the NCC window (2 + a larger radius = "
                                     "wider window at the same cost; COLMAP default 1).")
    patch_match_num_samples: int = Field(default=15, ge=1, description="COLMAP default 15.")
    patch_match_ncc_sigma: float = Field(default=0.6, gt=0.0, description="COLMAP default 0.6.")
    filter_min_ncc: float = Field(
        default=0.1, description="Filter: min NCC of a kept depth (COLMAP default 0.1; lower "
                                 "keeps more of the weak-texture surface).")
    filter_min_triangulation_angle: float = Field(
        default=3.0, ge=0.0, description="Filter: min triangulation angle, deg (COLMAP default 3).")
    filter_geom_consistency_max_cost: float = Field(
        default=1.0, gt=0.0, description="Filter: max forward-backward reprojection error, px "
                                         "(COLMAP default 1).")
    # --- contrast of the images COLMAP matches -----------------------------
    contrast: Literal["none", "clahe"] = Field(
        default="none",
        description="Images for SIFT and PatchMatch: 'none' = as acquired; 'clahe' = CLAHE on "
                    "the L channel (Lab). Only COLMAP's copies change: the colours of the "
                    "outputs come from the original images.")
    clahe_clip_limit: float = Field(default=3.0, gt=0.0, description="OpenCV CLAHE clipLimit.")
    clahe_tile_grid: int = Field(default=8, ge=1, description="OpenCV CLAHE tiles per side.")
    # --- hole filling with a prior run (COLMAP + learned model) ---------------
    prior_run_dir: Optional[str] = Field(
        default=None,
        description="Vision folder of a finished run of another model (e.g. "
                    "'RESULTS/20-11-2026/{sample}/vggt_omega-512/vision'; {sample} is replaced). "
                    "Its surface_mesh.ply is brought into COLMAP's frame (Sim3 on the camera "
                    "centres of the shared views), rendered as a depth map per view, corrected "
                    "by the smoothed COLMAP-minus-prior residual and used only where PatchMatch "
                    "left no depth. null = off.")
    prior_residual_sigma_px: float = Field(
        default=20.0, gt=0.0, description="Gaussian sigma (px) of the residual field "
                                          "interpolated into the holes.")
    prior_max_residual_rel: float = Field(
        default=0.03, gt=0.0, description="Overlap pixels with |COLMAP - prior| above this "
                                          "fraction of the depth are outliers (not used).")
    prior_min_weight: float = Field(
        default=0.02, ge=0.0, le=1.0,
        description="Below this smoothed overlap weight the residual is the view's median "
                    "(far from any COLMAP depth).")
    prior_max_hole_dist_px: float = Field(
        default=0.0, ge=0.0,
        description="Fill only hole pixels within this distance (px) of a COLMAP depth "
                    "(0 = all hole pixels where the prior has a surface).")
    prior_confidence: float = Field(
        default=0.5, ge=0.0, description="Confidence of the filled pixels (COLMAP's are 1).")
    prior_icp_iters: int = Field(
        default=0, ge=0,
        description="Rigid point-to-plane ICP iterations refining the prior -> COLMAP Sim3 "
                    "(fitted on the ArUco corners; on the camera centres if < 3 shared markers). "
                    "0 = off: on this mostly flat scene ICP is ill-posed sideways (~2 mm).")
    voxel_size_rel: float = Field(
        default=0.0, ge=0.0, description="Fusion voxel as a fraction of the median depth (as the feed-forward models).")
    max_points: int = Field(default=10_000_000, ge=1)
    confidence_percentile: float = Field(default=99.0, ge=0.0, le=100.0)
    num_threads: int = Field(default=-1, description="CPU threads (-1 = all).")


class ExternalMvsConfig(ColmapConfig):
    """Shared by ``vision.acmm`` / ``vision.acmmp`` / ``vision.openmvs``: the COLMAP
    sparse part (conditioning, SIFT, contrast, prior hole filling, fusion) as in
    ``vision.colmap`` (its patch_match_* / filter_* fields are not used), the
    external program, and the multi-view consistency filter of its depth maps
    (external_mvs.py; ACMM's fusion test)."""

    timeout_s: float = Field(default=7200.0, ge=0.0, description="Per external program (0 = none).")
    num_neighbors: int = Field(default=10, ge=1, description="Neighbour views per view (pair.txt).")
    consistency_reproj_px: float = Field(default=2.0, gt=0.0)
    consistency_rel_depth: float = Field(default=0.01, gt=0.0)
    consistency_normal_deg: float = Field(default=10.0, gt=0.0)
    consistency_min_views: int = Field(default=2, ge=1)


class AcmmConfig(ExternalMvsConfig):
    """``vision.acmm``: ACMM (Xu & Tao, CVPR 2019), built by bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh acmm."""

    executable: str = Field(default="third_party/ACMM/build/ACMM", description="Relative to the repo.")


class AcmmpConfig(ExternalMvsConfig):
    """``vision.acmmp``: ACMMP (planar priors), built by bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh acmmp.
    Its own fusion keeps a point with 1 agreeing view (+ the dynamic test)."""

    executable: str = Field(default="third_party/ACMMP/build/ACMMP", description="Relative to the repo.")
    consistency_min_views: int = Field(default=1, ge=1)


class OpenMvsConfig(ExternalMvsConfig):
    """``vision.openmvs``: OpenMVS InterfaceCOLMAP + DensifyPointCloud (conda-forge
    build in .mamba-mvs, bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh openmvs)."""

    bin_dir: str = Field(default=".mamba-mvs/bin", description="Folder of the OpenMVS programs (or its OpenMVS/).")
    resolution_level: int = Field(default=0, ge=0, description="0 = full resolution (OpenMVS default 1 = half).")
    number_views: int = Field(default=8, ge=0, description="Neighbour views per depth map (0 = all).")
    extra_args: List[str] = Field(default_factory=list, description="More DensifyPointCloud options.")


class LearnedMvsConfig(ExternalMvsConfig):
    """Shared by ``vision.geomvsnet`` / ``vision.mvsformerpp`` (learned_mvs.py):
    COLMAP sparse model + a cascade MVS network per reference view, then the
    consistency filter of ExternalMvsConfig."""

    repo_dir: str = Field(default="", description="Authors' repo clone, relative to the repo (Setup_extra_models.sh).")
    checkpoint: str = Field(default="", description="Weights file, relative to the repo.")
    num_src_views: int = Field(default=6, ge=1, description="Source views per reference view.")
    conf_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Photometric confidence kept.")


class GeomvsnetConfig(LearnedMvsConfig):
    """``vision.geomvsnet``: GeoMVSNet, released DTU checkpoint."""

    repo_dir: str = Field(default="third_party/geomvsnet")
    checkpoint: str = Field(default="checkpoints/geomvsnet/model_geomvsnet_release.ckpt")
    conf_threshold: float = Field(default=0.3, ge=0.0, le=1.0,
                                  description="Max probability of 4 planes (>= 0.25); authors' DTU fusion: 0.3.")


class MvsformerppConfig(LearnedMvsConfig):
    """``vision.mvsformerpp``: MVSFormer++ (tnt_ckpt = BlendedMVS + DTU fine-tuned, download by hand)."""

    repo_dir: str = Field(default="third_party/MVSFormerPlusPlus")
    checkpoint: str = Field(default="checkpoints/mvsformerpp/tnt_ckpt/model_best.pth")
    num_depths: int = Field(default=192, ge=2, description="Depth hypotheses of the range (first/last used).")
    tmp: List[float] = Field(default_factory=lambda: [5.0, 5.0, 5.0, 1.0], description="Authors' test 'tmp'.")


class Multiview3rConfig(FeedForwardConfig):
    """Shared by ``vision.must3r`` / ``cut3r`` / ``fast3r`` (multiview3r.py)."""

    conditioning: Literal["none", "k"] = Field(
        default="k", description="'k' = cameras fitted by PnP with the calibrated K; 'none' = the model's own.")
    zoom: float | Literal["auto"] = Field(default="auto")
    repo_dir: str = Field(default="")
    checkpoint: str = Field(default="")
    image_size: int = Field(default=512, ge=64, description="Long side (DUSt3R-style, sides multiple of 16).")
    conf_threshold: float = Field(default=1.0, ge=0.0, description="Absolute minimum of the model confidence (>= 1 by design).")
    conf_percentile: float = Field(
        default=30.0, ge=0.0, lt=100.0,
        description="Per view, drop the points below this percentile of the confidence (the "
                    "confidence scales differ between models; 0 = off).")


class Must3rConfig(Multiview3rConfig):
    repo_dir: str = Field(default="third_party/must3r")
    checkpoint: str = Field(default="checkpoints/must3r/MUSt3R_512.pth")
    amp: Literal["bf16", "fp16", "fp32"] = Field(default="bf16")
    refinement_iters: int = Field(default=1, ge=0)


class Cut3rConfig(Multiview3rConfig):
    repo_dir: str = Field(default="third_party/CUT3R")
    checkpoint: str = Field(default="checkpoints/cut3r/cut3r_512_dpt_4_64.pth")
    revisit: int = Field(default=2, ge=1, description="Passes over the views (the state is updated on the first).")


class Fast3rConfig(Multiview3rConfig):
    repo_dir: str = Field(default="third_party/fast3r")
    checkpoint: str = Field(default="checkpoints/fast3r/Fast3R_ViT_Large_512", description="HF snapshot folder.")


class Moge3Config(FeedForwardConfig):
    """``vision.moge3``: MoGe-3 per view + ArUco scale + robot poses (moge3_backend.py)."""

    conditioning: Literal["kpose"] = Field(default="kpose")
    zoom: float | Literal["auto"] = Field(default="auto")
    checkpoint: str = Field(default="Ruicheng/moge-3-vitl", description="HF id (cache) or local model.pt.")
    max_side: int = Field(default=1024, ge=64, description="Network input long side (no upscaling).")
    resolution_level: int = Field(default=9, ge=0, le=9)
    refine_steps: int = Field(default=3, ge=0)
    fp16: bool = Field(default=True)
    scale_from: Literal["aruco", "model"] = Field(
        default="aruco", description="Per-view scale: ArUco PnP depths, or MoGe's metric scale as is.")


class ReconstructionConfig(BaseModel):
    """Top-level configuration for `run_reconstruction`."""

    model_config = ConfigDict(extra="forbid")

    input: InputConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    aruco: ArucoConfig = Field(default_factory=ArucoConfig)
    surface: SurfaceConfig = Field(default_factory=SurfaceConfig)
    #: Reconstruction model (backends/registry.py). Its section below holds all
    #: its parameters; the sections of the other models are ignored.
    backend: str = Field(
        default=DEFAULT_BACKEND,
        description=f"Reconstruction model: one of {sorted(BACKENDS)}.",
    )
    #: Free label appended to the results folder name (<backend>[-<variant>]-<run_tag>),
    #: for configurations the variant keys do not tell apart (e.g. colmap-k-clahe,
    #: mast3r-sfm-sub2). null / "none" = no label.
    run_tag: Optional[str] = Field(
        default=None,
        description="Label appended to the model folder name (e.g. 'clahe' -> colmap-k-clahe).",
    )
    # One section per model (a new back-end adds its own here).
    mast3r: Mast3rConfig = Field(default_factory=Mast3rConfig)
    vggt_omega: VggtOmegaConfig = Field(default_factory=VggtOmegaConfig)
    pi3: Pi3Config = Field(default_factory=Pi3Config)
    da3: Da3Config = Field(default_factory=Da3Config)
    mapanything: MapAnythingConfig = Field(default_factory=MapAnythingConfig)
    dust3r: Dust3rConfig = Field(default_factory=Dust3rConfig)
    pow3r: Pow3rConfig = Field(default_factory=Pow3rConfig)
    colmap: ColmapConfig = Field(default_factory=ColmapConfig)
    acmm: AcmmConfig = Field(default_factory=AcmmConfig)
    acmmp: AcmmpConfig = Field(default_factory=AcmmpConfig)
    openmvs: OpenMvsConfig = Field(default_factory=OpenMvsConfig)
    geomvsnet: GeomvsnetConfig = Field(default_factory=GeomvsnetConfig)
    mvsformerpp: MvsformerppConfig = Field(default_factory=MvsformerppConfig)
    must3r: Must3rConfig = Field(default_factory=Must3rConfig)
    cut3r: Cut3rConfig = Field(default_factory=Cut3rConfig)
    fast3r: Fast3rConfig = Field(default_factory=Fast3rConfig)
    moge3: Moge3Config = Field(default_factory=Moge3Config)
    rerun: RerunConfig = Field(default_factory=RerunConfig)

    @field_validator("backend")
    @classmethod
    def _check_backend(cls, value: str) -> str:
        key = str(value or DEFAULT_BACKEND).strip().lower()
        if key not in BACKENDS:
            raise ValueError(f"backend {value!r} unknown; available: {sorted(BACKENDS)}")
        return key

    @model_validator(mode="after")
    def _check_backend_section(self) -> "ReconstructionConfig":
        if not isinstance(getattr(self, self.backend, None), BaseModel):
            raise ValueError(f"backend {self.backend!r} has no `{self.backend}:` section "
                             "in ReconstructionConfig (vision/config.py)")
        return self

    @model_validator(mode="after")
    def _resolve_paths(self) -> "ReconstructionConfig":
        """Resolve any relative paths to absolute, anchored at cwd."""
        if self.input.rgb_dir is not None:
            self.input.rgb_dir = Path(self.input.rgb_dir).expanduser()
        if self.input.pose_dir is not None:
            self.input.pose_dir = Path(self.input.pose_dir).expanduser()
        if self.input.camera_params_dir is not None:
            self.input.camera_params_dir = Path(self.input.camera_params_dir).expanduser()
        if self.output.root is not None:
            self.output.root = Path(self.output.root).expanduser()
        return self

    def to_yaml_dict(self) -> dict[str, Any]:
        """Return a pure-python dict with `Path` objects converted to strings."""
        return _jsonable(self.model_dump(mode="python"))

    def with_overrides(self, overrides: Mapping[str, Any]) -> "ReconstructionConfig":
        """Return a new config with dotted-path overrides applied.

        Example::

            cfg.with_overrides({
                "aruco.min_views_per_marker": 3,
                "mast3r.voxel_size": 0.002,
            })
        """
        base = copy.deepcopy(self.model_dump(mode="python"))
        for dotted_key, value in overrides.items():
            _set_dotted(base, dotted_key, value)
        return ReconstructionConfig.model_validate(base)


def _jsonable(obj: Any) -> Any:
    """Recursively convert `Path` to `str` and pydantic submodels to dicts."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, BaseModel):
        return _jsonable(obj.model_dump(mode="python"))
    return obj


def _set_dotted(root: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor: Any = root
    for part in parts[:-1]:
        if not isinstance(cursor, MutableMapping) or part not in cursor:
            raise KeyError(f"Unknown config path {dotted_key!r} at segment {part!r}")
        cursor = cursor[part]
    if not isinstance(cursor, MutableMapping) or parts[-1] not in cursor:
        raise KeyError(f"Unknown config path {dotted_key!r}")
    cursor[parts[-1]] = value


def load_config(path: str | Path) -> ReconstructionConfig:
    """Load a YAML file and validate it into a `ReconstructionConfig`."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {path} must be a mapping, got {type(data).__name__}")
    return ReconstructionConfig.model_validate(with_default_marker_edge(data, str(path)))


def save_config(cfg: ReconstructionConfig, path: str | Path) -> Path:
    """Serialize a config to YAML and return the written path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_yaml_dict(), f, sort_keys=False, default_flow_style=False)
    return path


def save_config_json(cfg: ReconstructionConfig, path: str | Path) -> Path:
    """Serialize a config to JSON (kept alongside the YAML in run folders)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_yaml_dict(), indent=2), encoding="utf-8")
    return path


__all__ = [
    "ArucoConfig",
    "InputConfig",
    "Mast3rConfig",
    "VggtOmegaConfig",
    "Pi3Config",
    "Da3Config",
    "MapAnythingConfig",
    "FeedForwardConfig",
    "PairwiseConfig",
    "Dust3rConfig",
    "Pow3rConfig",
    "ColmapConfig",
    "OutputConfig",
    "ReconstructionConfig",
    "RerunConfig",
    "SurfaceConfig",
    "load_config",
    "save_config",
    "save_config_json",
]
