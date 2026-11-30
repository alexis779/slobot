"""Build a COLMAP scan of the wooden block in the wrist-roll video.

The video is the real mobile-camera recording from scripts/record_wrist_roll_mobile.py.
Frames are posed with COLMAP, the block is masked, and the camera path is aligned to the
simulated wrist-roll sweep so the later SuGaR mesh can be reported in meters.
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

VIDEO = Path.home() / ".slobot" / "wrist_roll_center_real.mp4"
OUTPUT = Path.home() / ".slobot" / "wrist_cube_scan"
MIN_REGISTERED = 12
MAX_TRAINING_VIEWS = 48
HELD_OUT_STRIDE = 5


def _extract_frames(video: Path, raw_dir: Path) -> list[np.ndarray]:
    if not video.is_file():
        raise SystemExit(f"Missing video {video}")
    pattern = str(raw_dir / "frame_%04d.jpg")
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(video), "-start_number", "0", "-q:v", "2", pattern],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    paths = sorted(raw_dir.glob("frame_*.jpg"))
    return [cv2.imread(str(path)) for path in paths]


def _gripper_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    value, saturation = hsv[:, :, 2], hsv[:, :, 1]
    black = ((value < 28) & (saturation < 80)).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(black, 8)
    height, width = black.shape
    mask = np.zeros_like(black)
    for index in range(1, count):
        x, y, box_w, box_h, area = stats[index]
        touches = y <= 2 or x <= 2 or y + box_h >= height - 2 or x + box_w >= width - 2
        if touches and area > 400:
            mask[labels == index] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(mask, kernel, 1)


def _seed_box(frames: list[np.ndarray]) -> tuple[int, tuple[int, int, int, int]]:
    candidates = []
    for index in range(0, len(frames), 3):
        bgr = frames[index]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        local = cv2.GaussianBlur(gray, (0, 0), 25)
        peak = ((gray.astype(np.int16) - local.astype(np.int16)) > 14).astype(np.uint8) * 255
        peak[_gripper_mask(bgr) > 0] = 0
        peak = cv2.morphologyEx(peak, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(peak, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        height, width = gray.shape
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 500 < area < 4500:
                continue
            x, y, box_w, box_h = cv2.boundingRect(contour)
            short = max(min(box_w, box_h), 1)
            aspect = max(box_w, box_h) / short
            extent = area / float(box_w * box_h)
            if aspect > 2.4 or extent < 0.35:
                continue
            if x < 3 or y < 3 or x + box_w > width - 3 or y + box_h > height - 3:
                continue
            if y + box_h / 2 < height * 0.18:
                continue
            filled = np.zeros(gray.shape, np.uint8)
            cv2.drawContours(filled, [contour], -1, 255, -1)
            if not _looks_like_cube(bgr, filled):
                continue
            candidates.append({
                "index": index,
                "box": (x, y, box_w, box_h),
                "center": (x + box_w / 2, y + box_h / 2),
                "area": area,
            })
    if not candidates:
        raise SystemExit("Could not find the wooden block in the wrist video.")
    best_track = []
    for start, candidate in enumerate(candidates):
        track = [candidate]
        previous = candidate
        for nxt in candidates[start + 1 :]:
            gap = nxt["index"] - previous["index"]
            if gap <= 0 or gap > 15:
                break
            jump = np.hypot(nxt["center"][0] - previous["center"][0], nxt["center"][1] - previous["center"][1])
            if jump > 12 * gap:
                continue
            track.append(nxt)
            previous = nxt
        if len(track) > len(best_track):
            best_track = track
    seed = min(best_track, key=lambda item: abs(item["area"] - 1800))
    print(f"cube seed frame {seed['index']} box {seed['box']} track {len(best_track)}")
    return seed["index"], seed["box"]


def _track_boxes(frames: list[np.ndarray], seed_index: int, box: tuple[int, int, int, int]):
    def direction(step: int):
        tracker = cv2.TrackerMIL_create()
        tracker.init(frames[seed_index], box)
        found = {}
        index = seed_index
        while True:
            nxt = index + step
            if nxt < 0 or nxt >= len(frames):
                break
            ok, updated = tracker.update(frames[nxt])
            if not ok:
                break
            found[nxt] = tuple(int(value) for value in updated)
            index = nxt
        return found

    boxes = {seed_index: box}
    boxes.update(direction(1))
    boxes.update(direction(-1))
    return boxes


def _cube_mask(bgr: np.ndarray, box: tuple[int, int, int, int], gripper: np.ndarray) -> np.ndarray:
    height, width = gripper.shape
    x, y, box_w, box_h = box
    pad = int(0.55 * max(box_w, box_h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width - 1, x + box_w + pad), min(height - 1, y + box_h + pad)
    rect = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    grab = np.zeros((height, width), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, grab, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    mask = np.where((grab == cv2.GC_FGD) | (grab == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    gripper_pad = cv2.dilate(gripper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    mask[gripper_pad > 0] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    center = np.array([x + box_w / 2, y + box_h / 2])
    best = None
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 80:
            continue
        distance = np.linalg.norm(centroids[index] - center)
        if best is None or distance < best[0]:
            best = (distance, index, area)
    kept = np.zeros_like(mask)
    if best is None or best[2] > 15000:
        return kept
    kept[labels == best[1]] = 255
    kept = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if not _looks_like_cube(bgr, kept):
        return np.zeros_like(mask)
    return kept


def _looks_like_cube(bgr: np.ndarray, mask: np.ndarray) -> bool:
    count = int((mask > 0).sum())
    if count < 250 or count > 9000:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pixels = hsv[mask > 0]
    hue, saturation, value = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    if float(np.mean(value)) < 70 or float(np.mean(value)) > 215:
        return False
    if float(np.mean(value < 40)) > 0.2:
        return False
    if float(np.mean(value > 245)) > 0.15:
        return False
    # Green paper shifts the wood hue upward. The sheet itself is much more saturated.
    if not 8 <= float(np.median(hue)) <= 70:
        return False
    if float(np.median(saturation)) < 12 or float(np.median(saturation)) > 140:
        return False
    ys, xs = np.where(mask > 0)
    if float(ys.mean()) < bgr.shape[0] * 0.15:
        return False
    short = max(min(xs.max() - xs.min(), ys.max() - ys.min()), 1)
    aspect = max(xs.max() - xs.min(), ys.max() - ys.min()) / short
    return aspect < 3.0


def _track_cube(frames: list[np.ndarray]) -> dict[int, dict]:
    seed_index, box = _seed_box(frames)
    boxes = _track_boxes(frames, seed_index, box)
    tracked = {}
    for index, tracked_box in boxes.items():
        bgr = frames[index]
        gripper = _gripper_mask(bgr)
        cube = _cube_mask(bgr, tracked_box, gripper)
        if int((cube > 0).sum()) < 200:
            continue
        tracked[index] = {"box": tracked_box, "gripper": gripper, "cube": cube}
    if len(tracked) < MIN_REGISTERED:
        raise SystemExit(f"Only masked the block in {len(tracked)} frames.")
    return tracked


def _select_views(frames: list[np.ndarray], tracked: dict[int, dict]) -> list[dict]:
    scored = []
    for index, item in tracked.items():
        gray = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        score = float(lap[item["cube"] > 0].var()) if (item["cube"] > 0).any() else 0.0
        scored.append((score, index))
    scores = np.array([score for score, _ in scored])
    floor = float(np.percentile(scores, 20))
    sharp = [index for score, index in scored if score >= floor]
    if len(sharp) < 20:
        sharp = [index for _, index in sorted(scored, reverse=True)[: max(20, len(scored))]]
    sharp = sorted(sharp)
    if len(sharp) > MAX_TRAINING_VIEWS + MAX_TRAINING_VIEWS // HELD_OUT_STRIDE:
        positions = np.linspace(0, len(sharp) - 1, MAX_TRAINING_VIEWS + 8).round().astype(int)
        sharp = sorted({sharp[int(position)] for position in positions})
    return [{"index": index, **tracked[index]} for index in sharp]


def _write_overlays(folder: Path, frames, tracked, selected):
    folder.mkdir(parents=True, exist_ok=True)
    chosen = {item["index"] for item in selected}
    for index in range(0, len(frames), 8):
        vis = frames[index].copy()
        item = tracked.get(index)
        if item is not None:
            x, y, box_w, box_h = item["box"]
            cv2.rectangle(vis, (x, y), (x + box_w, y + box_h), (0, 255, 0), 1)
            vis[item["gripper"] > 0] = (vis[item["gripper"] > 0] * 0.45 + np.array([0, 0, 180]) * 0.55).astype(np.uint8)
            vis[item["cube"] > 0] = (vis[item["cube"] > 0] * 0.35 + np.array([0, 220, 0]) * 0.65).astype(np.uint8)
        label = "keep" if index in chosen else "skip"
        cv2.putText(vis, f"{index:03d} {label}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(folder / f"frame_{index:04d}.jpg"), vis)


# Same wrist camera as the wood-table scan. A blank green sheet cannot estimate this on its own.
CAMERA_PARAMS = "754.644669713144,768.3649527473788,320,240"


def _run_colmap(work: Path, images: Path, masks: Path, sparse_txt: Path):
    database = work / "database.db"
    sparse = work / "sparse_bin"
    if database.exists():
        database.unlink()
    if sparse.exists():
        shutil.rmtree(sparse)
    sparse.mkdir()
    if shutil.which("colmap"):
        runner = ["colmap"]
        image_path, mask_path, database_path, sparse_path = map(str, (images, masks, database, sparse))
    else:
        runner = [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "--entrypoint", "colmap",
            "-v", f"{work}:/work", "-w", "/work", "colmap/colmap:latest",
        ]
        image_path, mask_path, database_path, sparse_path = (
            "/work/" + images.relative_to(work).as_posix(),
            "/work/" + masks.relative_to(work).as_posix(),
            "/work/database.db",
            "/work/sparse_bin",
        )
    commands = [
        [
            "feature_extractor",
            "--database_path", database_path,
            "--image_path", image_path,
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model", "PINHOLE",
            "--ImageReader.camera_params", CAMERA_PARAMS,
            "--ImageReader.mask_path", mask_path,
            "--FeatureExtraction.use_gpu", "0",
            "--SiftExtraction.peak_threshold", "0.004",
        ],
        [
            "sequential_matcher",
            "--database_path", database_path,
            "--FeatureMatching.use_gpu", "0",
            "--SequentialMatching.overlap", "25",
            "--SequentialMatching.quadratic_overlap", "1",
        ],
        [
            "mapper",
            "--database_path", database_path,
            "--image_path", image_path,
            "--output_path", sparse_path,
            "--Mapper.min_model_size", "8",
            "--Mapper.multiple_models", "0",
            "--Mapper.ba_refine_focal_length", "0",
            "--Mapper.ba_refine_principal_point", "0",
            "--Mapper.ba_refine_extra_params", "0",
            # Frames have fewer features than the default 100-inlier initializer requires.
            "--Mapper.init_min_num_inliers", "30",
            "--Mapper.init_min_tri_angle", "8",
            "--Mapper.abs_pose_min_num_inliers", "15",
            "--Mapper.abs_pose_min_inlier_ratio", "0.15",
        ],
    ]
    for command in commands:
        print("colmap " + " ".join(command), flush=True)
        subprocess.check_call(runner + command)
    models = sorted(path for path in sparse.iterdir() if path.is_dir())
    if not models:
        raise SystemExit("COLMAP did not produce a reconstruction.")
    best = max(models, key=lambda path: (path / "images.bin").stat().st_size if (path / "images.bin").exists() else 0)
    sparse_txt.mkdir(parents=True, exist_ok=True)
    txt_path = "/work/sparse_full" if runner[0] == "docker" else str(sparse_txt)
    src_path = f"/work/sparse_bin/{best.name}" if runner[0] == "docker" else str(best)
    subprocess.check_call(runner + [
        "model_converter",
        "--input_path", src_path,
        "--output_path", txt_path,
        "--output_type", "TXT",
    ])


def _read_model(folder: Path) -> dict:
    cameras = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cameras[int(parts[0])] = {
            "model": parts[1],
            "width": int(parts[2]),
            "height": int(parts[3]),
            "params": [float(value) for value in parts[4:]],
        }
    images = []
    raw = [
        line
        for line in (folder / "images.txt").read_text().splitlines()
        if not line.startswith("#")
    ]
    if len(raw) % 2 != 0:
        raise SystemExit(f"Unexpected COLMAP images.txt layout in {folder}")
    for line in raw[::2]:
        parts = line.split()
        images.append({
            "id": int(parts[0]),
            "q": [float(value) for value in parts[1:5]],
            "t": [float(value) for value in parts[5:8]],
            "camera_id": int(parts[8]),
            "name": Path(parts[9]).name,
        })
    points = []
    points_path = folder / "points3D.txt"
    if points_path.exists():
        for line in points_path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            points.append({
                "id": int(parts[0]),
                "xyz": [float(value) for value in parts[1:4]],
                "rgb": [int(value) for value in parts[4:7]],
                "error": float(parts[7]),
            })
    return {"cameras": cameras, "images": images, "points": points}


def _project(xyz, image, camera) -> tuple[float, float, float] | None:
    rotation = _quat_to_matrix(image["q"])
    camera_xyz = rotation @ np.asarray(xyz, dtype=np.float64) + np.asarray(image["t"], dtype=np.float64)
    if camera_xyz[2] <= 1e-6:
        return None
    fx, fy, cx, cy = _intrinsics(camera)
    u = fx * camera_xyz[0] / camera_xyz[2] + cx
    v = fy * camera_xyz[1] / camera_xyz[2] + cy
    return float(u), float(v), float(camera_xyz[2])


def _intrinsics(camera: dict) -> tuple[float, float, float, float]:
    params = camera["params"]
    if camera["model"] in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE"}:
        return params[0], params[1], params[2], params[3]
    if camera["model"] in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL"}:
        return params[0], params[0], params[1], params[2]
    raise SystemExit(f"Unsupported COLMAP camera model {camera['model']}")


def _quat_to_matrix(quat: list[float]) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _camera_center(image: dict) -> np.ndarray:
    rotation = _quat_to_matrix(image["q"])
    return -rotation.T @ np.asarray(image["t"], dtype=np.float64)


def _paint_training(scene: Path, frames: list[np.ndarray], model: dict, training: list[dict]):
    """Write white-background training images and a cube-only sparse model."""
    images_dir = scene / "images"
    sparse = scene / "sparse" / "0"
    images_dir.mkdir(parents=True, exist_ok=True)
    sparse.mkdir(parents=True, exist_ok=True)
    distance_maps = []
    for image in training:
        occupied = np.where(image["view"]["cube"] > 0, 0, 255).astype(np.uint8)
        distance_maps.append(cv2.distanceTransform(occupied, cv2.DIST_L2, 3))
    inside = []
    nearby = []
    for point in model["points"]:
        hits = 0
        close = False
        for image, distance in zip(training, distance_maps):
            projected = _project(point["xyz"], image, model["cameras"][image["camera_id"]])
            if projected is None:
                continue
            u, v, _ = projected
            height, width = distance.shape
            ui, vi = int(round(u)), int(round(v))
            if not (0 <= ui < width and 0 <= vi < height):
                continue
            if distance[vi, ui] <= 0.5:
                hits += 1
            elif distance[vi, ui] < 25:
                close = True
        if hits >= 2:
            inside.append(point)
        elif close:
            nearby.append(point)
    kept_points = inside if len(inside) >= 30 else inside + nearby
    print(f"cube sparse points {len(kept_points)} / {len(model['points'])}")
    if len(kept_points) < 20:
        raise SystemExit("Too few COLMAP points project onto the wooden block.")

    for image in training:
        view = image["view"]
        painted = np.full_like(frames[view["index"]], 255)
        painted[view["cube"] > 0] = frames[view["index"]][view["cube"] > 0]
        cv2.imwrite(str(images_dir / image["name"]), painted)

    camera_ids = sorted({image["camera_id"] for image in training})
    with (sparse / "cameras.txt").open("w") as handle:
        handle.write("# Camera list with one line of data per camera:\n")
        handle.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        handle.write(f"# Number of cameras: {len(camera_ids)}\n")
        for camera_id in camera_ids:
            camera = model["cameras"][camera_id]
            params = " ".join(f"{value:.8f}" for value in camera["params"])
            handle.write(f"{camera_id} {camera['model']} {camera['width']} {camera['height']} {params}\n")
    with (sparse / "images.txt").open("w") as handle:
        handle.write("# Image list with two lines of data per image:\n")
        handle.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        handle.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        handle.write(f"# Number of images: {len(training)}\n")
        for image in training:
            quat = " ".join(f"{value:.8f}" for value in image["q"])
            trans = " ".join(f"{value:.8f}" for value in image["t"])
            handle.write(f"{image['id']} {quat} {trans} {image['camera_id']} {image['name']}\n\n")
    with (sparse / "points3D.txt").open("w") as handle:
        handle.write("# 3D point list with one line of data per point:\n")
        handle.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        handle.write(f"# Number of points: {len(kept_points)}\n")
        for index, point in enumerate(kept_points, start=1):
            xyz = " ".join(f"{value:.8f}" for value in point["xyz"])
            rgb = " ".join(str(value) for value in point["rgb"])
            handle.write(f"{index} {xyz} {rgb} {point['error']:.8f}\n")


def _write_held_out(folder: Path, frames, model: dict, held_out: list[dict]):
    folder.mkdir(parents=True, exist_ok=True)
    masks = folder / "masks"
    images = folder / "images"
    masks.mkdir()
    images.mkdir()
    payload = []
    for image in held_out:
        view = image["view"]
        name = image["name"]
        cv2.imwrite(str(images / name), frames[view["index"]])
        cv2.imwrite(str(masks / name), view["cube"])
        camera = model["cameras"][image["camera_id"]]
        fx, fy, cx, cy = _intrinsics(camera)
        payload.append({
            "name": name,
            "frame_index": view["index"],
            "width": camera["width"],
            "height": camera["height"],
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "qw": image["q"][0],
            "qx": image["q"][1],
            "qy": image["q"][2],
            "qz": image["q"][3],
            "tx": image["t"][0],
            "ty": image["t"][1],
            "tz": image["t"][2],
        })
    (folder / "poses.json").write_text(json.dumps(payload, indent=2))


def _umeyama(src: np.ndarray, dst: np.ndarray):
    count, dim = src.shape
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_d = src - mu_src
    dst_d = dst - mu_dst
    cov = dst_d.T @ src_d / count
    u, singular, vt = np.linalg.svd(cov)
    sign = np.eye(dim)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1, -1] = -1
    rotation = u @ sign @ vt
    variance = (src_d ** 2).sum() / count
    scale = float(np.trace(np.diag(singular) @ sign) / variance)
    translation = mu_dst - scale * rotation @ mu_src
    return scale, rotation, translation


def _align_to_robot(output: Path, registered: list[dict]):
    centers = _robot_camera_centers()
    np.save(output / "robot_centers.npy", centers)
    best = None
    src_all = np.stack([_camera_center(image) for image in registered])
    indices = np.array([image["view"]["index"] for image in registered])
    for shift in range(-90, 91):
        rows = []
        targets = []
        for center, index in zip(src_all, indices):
            sim_index = int(index) + shift
            if 0 <= sim_index < len(centers):
                rows.append(center)
                targets.append(centers[sim_index])
        if len(rows) < 8:
            continue
        src = np.stack(rows)
        dst = np.stack(targets)
        scale, rotation, translation = _umeyama(src, dst)
        predicted = scale * (src @ rotation.T) + translation
        rmse = float(np.sqrt(((predicted - dst) ** 2).sum(axis=1).mean()))
        if best is None or rmse < best["rmse"]:
            best = {
                "scale": scale,
                "rotation": rotation.tolist(),
                "translation": translation.tolist(),
                "shift": shift,
                "rmse": rmse,
                "convention": "p_robot = scale * R @ p_colmap + t",
            }
    if best is None:
        print("Could not align COLMAP cameras to the robot path.")
        return None
    (output / "alignment.json").write_text(json.dumps(best, indent=2))
    print(f"camera-path alignment rmse={best['rmse']:.4f} m scale={best['scale']:.4f} shift={best['shift']}")
    return best


def _robot_camera_centers() -> np.ndarray:
    import torch

    sweep_path = Path(__file__).resolve().parents[1] / "record_wrist_roll_mobile.py"
    spec = importlib.util.spec_from_file_location("record_wrist_roll_mobile", sweep_path)
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    from slobot.so_arm_100 import SoArm100

    arm = SoArm100(show_viewer=False, fps=sweep.FPS, should_start=False)
    genesis = arm.genesis
    genesis.start()
    genesis.build()
    entity = genesis.entity
    preset = torch.tensor(arm.preset_qpos(sweep.PRESET), dtype=torch.float32)
    wrist_idx = int(entity.get_joint("Wrist_Roll").idx_local)
    pitch_idx = int(entity.get_joint("Pitch").idx_local)
    wrist_min, wrist_max = sweep._dof_limits(entity.get_dofs_limit(), wrist_idx)
    home = sweep.INITIAL_WRIST
    n_pause = max(1, round(sweep.PAUSE_SECONDS * sweep.FPS))
    n_hold = max(1, round(sweep.HOLD_SECONDS * sweep.FPS))
    centers = []

    def visit(angle: float):
        qpos = sweep._pose_for_wrist(
            preset, wrist_idx, pitch_idx, angle, float(preset[pitch_idx]), wrist_min
        )
        sweep._command(entity, qpos)
        genesis.step()
        genesis.link_camera.move_to_attach()
        centers.append([float(value) for value in genesis.link_camera.get_pos().detach().reshape(-1)[:3]])

    visit(home)
    for _ in range(n_pause):
        visit(home)
    for angle in sweep._wrist_targets(wrist_min, wrist_max):
        visit(float(angle))
    for _ in range(n_hold):
        visit(home)
    genesis.stop()
    return np.asarray(centers, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Prepare a posed, masked scan of the wrist-roll cube.")
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--skip-robot", action="store_true")
    parser.add_argument("--skip-colmap", action="store_true")
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists():
        shutil.rmtree(output)
    raw_dir = output / "raw"
    raw_dir.mkdir(parents=True)
    frames = _extract_frames(args.video.expanduser(), raw_dir)
    print(f"extracted {len(frames)} frames", flush=True)
    tracked = _track_cube(frames)
    selected = _select_views(frames, tracked)
    print(f"tracked {len(tracked)} frames, selected {len(selected)} views", flush=True)
    _write_overlays(output / "overlays", frames, tracked, selected)
    if args.skip_colmap:
        print(output)
        return

    colmap_images = output / "colmap_images"
    gripper_masks = output / "gripper_masks"
    colmap_images.mkdir()
    gripper_masks.mkdir()
    for item in selected:
        name = f"frame_{item['index']:04d}.jpg"
        item["name"] = name
        cv2.imwrite(str(colmap_images / name), frames[item["index"]])
        mask_name = Path(name).with_suffix(".png").name
        cv2.imwrite(str(gripper_masks / mask_name), np.where(item["gripper"] > 0, 0, 255).astype(np.uint8))

    sparse_txt = output / "sparse_full"
    _run_colmap(output, colmap_images, gripper_masks, sparse_txt)
    model = _read_model(sparse_txt)
    by_name = {item["name"]: item for item in selected}
    registered = []
    for image in model["images"]:
        view = by_name.get(image["name"])
        if view is None:
            continue
        image["view"] = view
        registered.append(image)
    registered.sort(key=lambda image: image["view"]["index"])
    print(f"COLMAP registered {len(registered)} / {len(selected)} views", flush=True)
    held_out = registered[HELD_OUT_STRIDE - 1 :: HELD_OUT_STRIDE]
    held_names = {image["name"] for image in held_out}
    training = [image for image in registered if image["name"] not in held_names]
    _paint_training(output / "sugar", frames, model, training)
    _write_held_out(output / "heldout", frames, model, held_out)
    alignment = None if args.skip_robot else _align_to_robot(output, registered)
    ready = {
        "registered": len(registered),
        "training": len(training),
        "heldout": len(held_out),
        "min_registered": MIN_REGISTERED,
        "ok": len(registered) >= MIN_REGISTERED and len(training) >= 8,
        "alignment": alignment is not None,
    }
    (output / "ready.json").write_text(json.dumps(ready, indent=2))
    print(json.dumps(ready), flush=True)
    if not ready["ok"]:
        raise SystemExit(f"COLMAP registered {len(registered)} views, which is not enough to train a mesh.")
    print(output)


if __name__ == "__main__":
    main()
