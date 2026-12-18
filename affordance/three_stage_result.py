from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import validate_transform
from .three_stage_config import ThreeStageConfig
from .target_geometry import opening_from_model, unit_axis, weighted_modal_center
from .dropper_instances import rank_dropper_models
from .base_table_plane import validate_table_initialization_result

LOG = logging.getLogger(__name__)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return value


def _points(value: Any, label: str, minimum: int) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if minimum == 0 and result.size == 0:
        result = result.reshape(0, 3)
    if result.ndim != 2 or result.shape[1:] != (3,) or len(result) < minimum:
        raise ValueError(f"{label} must contain at least {minimum} three-dimensional points.")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} contains NaN or infinity.")
    return result


def _read_ply_xyz(path: Path) -> np.ndarray:
    """Read the binary vertex-only PLY exported by this server, without modifying it."""
    type_map = {
        "char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2",
        "int": "<i4", "uint": "<u4", "float": "<f4", "double": "<f8",
    }
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        if handle.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError(f"Only binary_little_endian PLY is supported: {path}")
        count = None
        vertex_properties: list[tuple[str, str]] = []
        current_element = None
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"PLY header has no end_header: {path}")
            parts = line.decode("ascii").strip().split()
            if not parts:
                continue
            if parts[0] == "end_header":
                break
            if parts[0] == "element":
                current_element = parts[1]
                if current_element == "vertex":
                    count = int(parts[2])
            elif parts[0] == "property" and current_element == "vertex":
                if len(parts) != 3 or parts[1] not in type_map:
                    raise ValueError(f"Unsupported PLY vertex property in {path}: {parts}")
                vertex_properties.append((parts[2], type_map[parts[1]]))
        if count is None or count < 3 or not {"x", "y", "z"}.issubset(name for name, _ in vertex_properties):
            raise ValueError(f"PLY has invalid vertex metadata: {path}")
        data = np.fromfile(handle, dtype=np.dtype(vertex_properties), count=count)
        if len(data) != count:
            raise ValueError(f"Truncated PLY vertex data: {path}")
    xyz = np.column_stack((data["x"], data["y"], data["z"])).astype(float)
    if not np.all(np.isfinite(xyz)):
        raise ValueError(f"PLY contains non-finite vertices: {path}")
    return xyz


def _rms_radius(points: np.ndarray) -> float:
    median = np.median(points, axis=0)
    return float(np.sqrt(np.mean(np.sum((points - median) ** 2, axis=1))))


def _region_scores(root: Path, region: dict, points: np.ndarray):
    """Only consume scores whose XYZ ordering matches the authoritative result."""
    if "scores" in region:
        return np.asarray(region["scores"], dtype=float)
    artifact = region.get("points_world_npz_artifact")
    if artifact is None:
        return None
    if not isinstance(artifact, str) or Path(artifact).is_absolute() or ".." in Path(artifact).parts:
        raise ValueError("Affordance score artifact must be a safe relative NPZ path.")
    with np.load(root / artifact, allow_pickle=False) as archive:
        if "scores" not in archive or "points_world" not in archive:
            raise ValueError(f"Score artifact lacks aligned points_world/scores: {artifact}")
        saved = archive["points_world"]
        if saved.shape != points.shape or not np.allclose(saved, points, atol=1e-6, rtol=0):
            raise ValueError(f"Score artifact XYZ/order does not match result points: {artifact}")
        return np.array(archive["scores"], dtype=float)


def _circle_from_partial_rim(points: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Fit XY circle to the returned rim arc; do not use its biased median as cup center."""
    xy = points[:, :2]
    origin = np.mean(xy, axis=0)
    centered = xy - origin
    design = np.column_stack((2.0 * centered, np.ones(len(centered))))
    rhs = np.sum(centered * centered, axis=1)
    coefficients, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
    if rank < 3:
        raise ValueError("Beaker mouth points do not span a circle arc.")
    center = coefficients[:2] + origin
    radius_sq = float(coefficients[2] + coefficients[:2] @ coefficients[:2])
    if radius_sq <= 0:
        raise ValueError("Beaker mouth circle radius is invalid.")
    radius = float(np.sqrt(radius_sq))
    distances = np.linalg.norm(xy - center, axis=1)
    residual = float(np.sqrt(np.mean((distances - radius) ** 2)))
    angles = np.sort(np.mod(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]), 2 * np.pi))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    arc_span = float(2 * np.pi - np.max(gaps))
    return center, radius, residual, arc_span


@dataclass(frozen=True)
class BottleGraspRegion:
    points: np.ndarray
    scores: np.ndarray | None
    axis: np.ndarray
    obstacle_top_base_m: float


@dataclass(frozen=True)
class SceneGeometry:
    stopper_grasp: np.ndarray
    bottle_body_grasp: np.ndarray
    bottle_axis_out: np.ndarray
    bottle_mouth_approx: np.ndarray
    beaker_mouth_center: np.ndarray
    beaker_inner_radius_estimate_m: float
    dropper_bulb_grasp: np.ndarray
    quality_report: dict[str, Any]
    source_job_id: str
    source_capture_id: str
    dropper_bulb_grasps: dict[str, np.ndarray] = field(default_factory=dict)
    dropper_instance_ids: dict[str, str] = field(default_factory=dict)
    dropper_size_ranking: dict[str, Any] = field(default_factory=dict)
    model_artifacts: dict[str, str] = field(default_factory=dict)
    bottle_grasp_region: BottleGraspRegion | None = None

    def dropper_grasp(self, role: str) -> np.ndarray:
        if role == "single" and not self.dropper_instance_ids:
            return self.dropper_bulb_grasp
        if role not in self.dropper_bulb_grasps:
            raise ValueError(f"Scene has no independent {role} dropper.")
        return self.dropper_bulb_grasps[role]

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_job_id": self.source_job_id,
            "source_capture_id": self.source_capture_id,
            "stopper_grasp_base_m": self.stopper_grasp.tolist(),
            "bottle_body_grasp_base_m": self.bottle_body_grasp.tolist(),
            "bottle_axis_out_base": self.bottle_axis_out.tolist(),
            "bottle_mouth_approx_base_m": self.bottle_mouth_approx.tolist(),
            "beaker_mouth_center_base_m": self.beaker_mouth_center.tolist(),
            "beaker_inner_radius_estimate_m": self.beaker_inner_radius_estimate_m,
            "dropper_bulb_grasp_base_m": self.dropper_bulb_grasp.tolist(),
            "dropper_bulb_grasps_base_m": {k: v.tolist() for k, v in self.dropper_bulb_grasps.items()},
            "dropper_instance_ids": self.dropper_instance_ids,
            "dropper_size_ranking": self.dropper_size_ranking,
            "model_artifacts": self.model_artifacts,
            "quality_report": self.quality_report,
            "beaker_opening": self.quality_report.get("beaker_opening"),
            "method_note": "Grasps use axial-mode local weighting; receiving target is the hollow rim-plane opening, not cup-wall points. Mouth/tip offsets remain physical configuration.",
        }


def load_scene(config: ThreeStageConfig) -> SceneGeometry:
    root = config.result_dir
    capture = _read_json(config.capture_dir / "capture_info.json")
    job = _read_json(root / "job.json")
    result = _read_json(root / "result.json")
    capture_id = config.capture_dir.name
    if capture.get("capture_id") != capture_id or result.get("capture_id") != capture_id:
        raise ValueError("Capture/result IDs do not match the configured directory.")
    if capture.get("world_frame") != "base" or capture.get("ee_frame") != "flange":
        raise ValueError("Capture coordinate frames do not match the tool0 calibration convention.")
    if job.get("state") != "completed" or job.get("job_id") != result.get("job_id"):
        raise ValueError("Result job is not completed or job IDs disagree.")
    if result.get("frame") != "world" or result.get("units") != "meters":
        raise ValueError("Result must be in world/base frame and meters.")
    if result.get("model_transform_convention") != "p_world = T_world_object @ [scale * p_object, 1]":
        raise ValueError("Unrecognized model transform convention.")
    if result.get("calibration", {}).get("ee_frame") != "tool0":
        raise ValueError("Server calibration must report ee_frame=tool0.")
    if result.get("calibration", {}).get("world_frame") != "base":
        raise ValueError("Server calibration must report world_frame=base.")
    required_names = config.object_names
    if result.get("table_plane_reference") is not None:
        validate_table_initialization_result(result, required_names)
    objects = result.get("objects")
    if not isinstance(objects, dict) or any(name not in objects for name in required_names):
        missing = [name for name in required_names if not isinstance(objects, dict) or name not in objects]
        raise ValueError(f"Result is missing required objects {missing}. Dual-dropper mode requires new dropper_a/dropper_b reconstruction; old single-dropper results require explicit droppers.count=1.")

    model_clouds: dict[str, np.ndarray] = {}
    model_quality: dict[str, Any] = {}
    warnings: list[str] = []
    for name in required_names:
        obj = objects[name]
        transform = validate_transform(obj.get("T_world_object"), f"{name}.T_world_object")
        scale = np.asarray(obj.get("scale"), dtype=float)
        if scale.shape == ():
            scale = np.repeat(scale, 3)
        if scale.shape != (3,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError(f"{name} has invalid scale.")
        artifact = obj.get("model_points_world_artifact")
        if not isinstance(artifact, str) or artifact.startswith("/") or ".." in Path(artifact).parts:
            raise ValueError(f"{name} has an unsafe model artifact path.")
        model_clouds[name] = _read_ply_xyz(root / artifact)
        canonical_path = root / "models" / f"{name}_canonical.ply"
        world_mesh_path = root / "models" / f"{name}_world_mesh.ply"
        canonical = _read_ply_xyz(canonical_path)
        world_mesh = _read_ply_xyz(world_mesh_path)
        if canonical.shape != world_mesh.shape:
            raise ValueError(f"{name} canonical and world mesh vertex counts disagree.")
        reproduced = (transform[:3, :3] @ (canonical * scale).T).T + transform[:3, 3]
        reproduction_error = np.linalg.norm(reproduced - world_mesh, axis=1)
        maximum_error = float(np.max(reproduction_error))
        if maximum_error > 1e-4:
            raise ValueError(f"{name} pose/scale does not reproduce its world mesh ({maximum_error:.5f} m).")
        pose_path = root / "02_sam3d" / name / "pose_result.json"
        pose = _read_json(pose_path)
        iou = float(pose.get("silhouette_iou", float("nan")))
        if not np.isfinite(iou) or iou < config.quality.minimum_silhouette_iou:
            warnings.append(
                f"{name} silhouette IoU {iou:.3f} is below advisory value "
                f"{config.quality.minimum_silhouette_iou:.3f}; inspect its overlay."
            )
        model_quality[name] = {
            "silhouette_iou": iou,
            "model_vertices": len(model_clouds[name]),
            "canonical_to_world_mesh_max_error_m": maximum_error,
        }

    ranking = rank_dropper_models(model_clouds, config.dropper_minimum_size_ratio) if config.dropper_count == 2 else {}
    if ranking:
        declared = result.get("dropper_size_ranking")
        if declared is not None and (
            not isinstance(declared, dict) or declared.get("method") != ranking["method"]
            or declared.get("small_id") != ranking["small_id"] or declared.get("large_id") != ranking["large_id"]
        ):
            raise ValueError("Server/local metric dropper size ranking disagrees; refusing role assignment.")
    dropper_ids = {"small": ranking["small_id"], "large": ranking["large_id"]} if ranking else {"single": "dropper"}

    region_paths = {
        "stopper": ("wide_mouth_bottle", "stopper", config.quality.maximum_stopper_rms_m),
        "body_grasp": ("wide_mouth_bottle", "body_grasp", config.quality.maximum_body_rms_m),
        "beaker_mouth": ("beaker", "mouth", config.quality.maximum_beaker_mouth_rms_m),
    }
    for role, object_name in dropper_ids.items():
        alias = "bulb" if role == "single" else f"bulb_{role}"
        region_paths[alias] = (object_name, "bulb", config.quality.maximum_bulb_rms_m)
    regions: dict[str, np.ndarray] = {}
    region_scores: dict[str, np.ndarray | None] = {}
    region_quality: dict[str, Any] = {}
    for alias, (object_name, region_name, maximum_rms) in region_paths.items():
        region = objects[object_name].get("affordance_regions", {}).get(region_name)
        receiving_surface = alias == "beaker_mouth"
        if receiving_surface and region is None:
            region = {}
        if not isinstance(region, dict):
            raise ValueError(f"Missing {object_name}.{region_name} affordance.")
        # Wall-projected mouth points are optional diagnostics. The receiving
        # opening is inferred from the model rim, including when this is empty.
        points = _points(region.get("points_world", []), alias, 0 if receiving_surface else 3)
        if not receiving_surface and len(points) < config.quality.minimum_region_points:
            warnings.append(
                f"{alias} has {len(points)} points, below advisory support "
                f"{config.quality.minimum_region_points}; inspect the region overlay."
            )
        artifact = region.get("points_world_artifact")
        if (not receiving_surface or artifact is not None) and (
            not isinstance(artifact, str) or artifact.startswith("/") or ".." in Path(artifact).parts
        ):
            raise ValueError(f"{alias} has an unsafe region artifact path.")
        if not receiving_surface and not (root / artifact).is_file():
            raise ValueError(f"Missing affordance PLY: {artifact}")
        metric_path = root / "01_affordance" / object_name / region_name / "quality_metrics.json"
        metrics = _read_json(metric_path) if metric_path.is_file() or not receiving_surface else {}
        if not receiving_surface and metrics.get("valid") is not True:
            warnings.append(f"{alias} server affordance quality flag is not valid; inspect before any motion.")
        scores = _region_scores(root, region, points) if alias != "beaker_mouth" else None
        rms = _rms_radius(points) if len(points) else None
        if not receiving_surface and rms is not None and rms > maximum_rms:
            warnings.append(
                f"{alias} region RMS radius {rms:.4f} m exceeds advisory value "
                f"{maximum_rms:.4f} m; inspect the region overlay."
            )
        regions[alias] = points
        region_scores[alias] = scores
        region_quality[alias] = {
            "source_object": object_name,
            "points": len(points), "rms_radius_m": rms,
            "argmax_uv": metrics.get("argmax_uv"), "target_peak": metrics.get("target_peak"),
        }

    separation_path = root / "01_affordance/wide_mouth_bottle/separation_metrics.json"
    separation = _read_json(separation_path) if separation_path.is_file() else {}
    if separation.get("valid") is not True or float(separation.get("top_region_iou", 1.0)) > 0.20:
        warnings.append("Stopper/body image affordances may overlap; inspect both regions before grasping.")
    def object_axis(name):
        direction = unit_axis(objects[name].get("main_axis_world", [0, 0, 1]))
        return -direction if direction[2] < 0 else direction

    bounds = (config.base.motion.workspace_min, config.base.motion.workspace_max)
    centers, center_reports = {}, {}
    grasp_sources = [("stopper", "wide_mouth_bottle"), ("body_grasp", "wide_mouth_bottle")]
    grasp_sources.extend(("bulb" if role == "single" else f"bulb_{role}", name) for role, name in dropper_ids.items())
    for alias, name in grasp_sources:
        centers[alias], center_reports[alias] = weighted_modal_center(
            regions[alias], region_scores[alias], object_axis(name),
            config=config.grasp_center, bounds=bounds,
        )
    stopper_region_center, body_region_center = centers["stopper"], centers["body_grasp"]
    separation_m = float(np.linalg.norm(stopper_region_center - body_region_center))
    if separation_m < config.quality.minimum_stopper_body_separation_m:
        warnings.append(
            f"Stopper/body centers are {separation_m:.4f} m apart, below advisory separation "
            f"{config.quality.minimum_stopper_body_separation_m:.4f} m."
        )

    bottle_model = model_clouds["wide_mouth_bottle"]
    top = bottle_model[bottle_model[:, 2] >= np.quantile(bottle_model[:, 2], 0.95)]
    bottle_xy = np.median(top[:, :2], axis=0)
    if np.linalg.norm(bottle_xy - stopper_region_center[:2]) > 0.025:
        warnings.append("Stopper region is over 25 mm from the reconstructed bottle-top axis.")
    stopper_grasp = stopper_region_center
    body_grasp = body_region_center
    # Preserve the existing vertical extraction/pour convention. The modal
    # estimator may use a tilted object axis, but changing surface-center XY
    # must not silently change the commanded pulling direction.
    axis = np.array([0.0, 0.0, 1.0])
    if separation_m < 1e-9:
        raise ValueError("Bottle body and stopper centers coincide; no extraction axis can be constructed.")
    if float((stopper_grasp - body_grasp) @ axis) < 0:
        axis = -axis
    if axis[2] < config.quality.minimum_bottle_axis_world_z:
        warnings.append("Bottle axis is less upright than the configured advisory value.")

    opening = opening_from_model(
        model_clouds["beaker"], object_axis("beaker"), config=config.beaker_opening,
    )
    beaker_mouth = np.asarray(opening["center_world_m"])
    beaker_center_xy = beaker_mouth[:2]
    radius = opening["inner_radius_estimate_m"]
    circle_residual, arc_span = opening["residual_rms_m"], opening["arc_span_rad"]
    quality = config.quality
    if not quality.minimum_beaker_radius_m <= radius <= quality.maximum_beaker_radius_m:
        warnings.append(f"Fitted beaker mouth radius {radius:.4f} m is outside advisory bounds.")
    if circle_residual > quality.maximum_beaker_circle_residual_m or arc_span < quality.minimum_beaker_arc_rad:
        warnings.append(
            f"Beaker mouth arc fit is weak (RMS {circle_residual:.4f} m, "
            f"span {arc_span:.2f} rad); inspect the rim overlay."
        )
    beaker_model = model_clouds["beaker"]
    model_xy = np.median(beaker_model[:, :2], axis=0)
    if np.linalg.norm(beaker_center_xy - model_xy) > 0.015:
        warnings.append("Fitted beaker mouth center is over 15 mm from the reconstructed beaker center.")
    bulb_centers = {role: centers["bulb" if role == "single" else f"bulb_{role}"] for role in dropper_ids}
    # Legacy field remains a read-only alias for compatibility; dual-stage
    # planning always requests an explicit small/large role instead.
    bulb = bulb_centers["small"] if ranking else bulb_centers["single"]
    bottle_mouth = stopper_grasp + axis * config.bottle.stopper_center_to_mouth_m
    report = {
        "models": model_quality,
        "regions": region_quality,
        "grasp_centers": center_reports,
        "beaker_opening": opening,
        "dropper_size_ranking": ranking,
        "stopper_body_center_distance_m": separation_m,
        "stopper_body_top_region_iou": separation.get("top_region_iou"),
        "beaker_circle_fit": {
            "radius_m": radius, "residual_rms_m": circle_residual,
            "arc_span_rad": arc_span,
            "mouth_z_from_opening_plane_m": float(beaker_mouth[2]),
            "method": opening["method"],
            "raw_region_median_base_m": np.median(regions["beaker_mouth"], axis=0).tolist() if len(regions["beaker_mouth"]) else None,
        },
        "canonical_model_stability": "not guaranteed by server; no cross-capture canonical anchors used",
        "warnings": warnings,
        "table_initialization_reference": {
            "requested_for_new_solve": config.table_constraint_enabled,
            "server_reported_reference": result.get("table_plane_reference"),
            "postsolve_scene_transform_applied": False,
        },
    }
    model_artifacts = {name: objects[name]["model_points_world_artifact"] for name in required_names}
    for warning in warnings:
        LOG.warning("Scene quality advisory: %s", warning)
    return SceneGeometry(
        stopper_grasp=stopper_grasp,
        bottle_body_grasp=body_grasp,
        bottle_axis_out=axis,
        bottle_mouth_approx=bottle_mouth,
        beaker_mouth_center=beaker_mouth,
        beaker_inner_radius_estimate_m=radius,
        dropper_bulb_grasp=bulb,
        quality_report=report,
        source_job_id=str(result["job_id"]),
        source_capture_id=capture_id,
        dropper_bulb_grasps=bulb_centers,
        dropper_instance_ids=dropper_ids if ranking else {},
        dropper_size_ranking=ranking,
        model_artifacts=model_artifacts,
        bottle_grasp_region=BottleGraspRegion(
            points=regions["body_grasp"],
            scores=region_scores["body_grasp"],
            axis=object_axis("wide_mouth_bottle"),
            # The initial model includes the stopper. Counting it keeps the
            # upper bound conservative without inferring a glass rim from scores.
            obstacle_top_base_m=float(max(bottle_model[:, 2].max(), regions["body_grasp"][:, 2].max())),
        ),
    )
