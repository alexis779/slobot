"""Sweep the wrist through its full range and show the table area that stays in the camera image.

The arm starts at the center preset with Wrist_Roll at +π/2. The other joints stay there, except a
shoulder pitch lift once a wrist stop would put the jaw on the table or the ball. The green marks
are the table points that remain inside the image, and clear of the jaws, for every wrist angle. The blue outline is the part of the table inside the image at the
current angle. The viewer stays open afterward.
Pass --feetech to command the real follower arm. Pass --video-id 2 to also record /dev/video2.
"""

import argparse
import math
import signal
import struct
import subprocess
import time
from pathlib import Path

import genesis as gs
import torch
from genesis.utils import geom as gu

from slobot.configuration import Configuration
from slobot.feetech import Feetech
from slobot.so_arm_100 import SoArm100

JAW_JOINT = "Jaw"
PRESET = "center"
FPS = 30
SWEEP_SECONDS = 6.0
PAUSE_SECONDS = 10.0
HOLD_SECONDS = 0.5
SETTLE_STEPS = 10
MARKER_RADIUS = 0.008
BALL_RADIUS = 0.012
TCP_RADIUS = 0.01
TCP_HEIGHT = 0.07
TRACE_RADIUS = 0.003
RAY_MISS_LIMIT = 0.002
ROT_TOL = 0.05
MIN_TCP_Z = 0.05
INITIAL_WRIST = math.pi / 2
# On the way to the low stop the fixed jaw swings across the table, so the shoulder pitches up.
# On the first roll to the high stop the jaw stays clear until this angle, then it meets the ball.
CLEAR_WRIST = -1.5
CLEAR_WRIST_HIGH = 2.03
CLEAR_PITCH = 0.25
IMAGE_MARGIN = 0.92
FIXED_OUTPUT = Path(Configuration.WORK_DIR) / "wrist_roll_center_fixed.mp4"
SIDE_OUTPUT = Path(Configuration.WORK_DIR) / "wrist_roll_center_side.mp4"
MOBILE_OUTPUT = Path(Configuration.WORK_DIR) / "wrist_roll_center_mobile.mp4"
REAL_OUTPUT = Path(Configuration.WORK_DIR) / "wrist_roll_center_real.mp4"


def main():
    args = _parse_args()
    feetech = Feetech(qpos_map=Configuration.MJCF_QPOS_MAP) if args.feetech else None
    real_recording = [None]
    try:
        _record(feetech, args.video_id, real_recording)
    finally:
        _stop_real_recording(real_recording[0])
        if feetech is not None:
            feetech.go_to_rest()


def _parse_args():
    parser = argparse.ArgumentParser(description="Rotate the jaw about a fixed tool center and record the fixed camera.")
    parser.add_argument(
        "--video-id",
        type=int,
        help="V4L2 device index to record during the sweep, for example 2 for /dev/video2.",
    )
    parser.add_argument(
        "--feetech",
        action="store_true",
        help="Command the real follower arm from the sim joint positions.",
    )
    args = parser.parse_args()
    if args.feetech and args.video_id is None:
        parser.error("--video-id is required with --feetech")
    return args


def _camera_device(video_id: int) -> str:
    return f"/dev/video{video_id}"


def _start_real_recording(video_id: int, path: Path) -> subprocess.Popen:
    device = _camera_device(video_id)
    if not Path(device).exists():
        raise RuntimeError(f"{device} is not available")
    command = [
        "ffmpeg",
        "-loglevel", "error",
        "-f", "v4l2",
        "-input_format", "yuyv422",
        "-video_size", "640x480",
        "-framerate", str(FPS),
        "-i", device,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-y",
        str(path),
    ]
    for attempt in range(5):
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        time.sleep(0.4)
        if process.poll() is None:
            return process
        time.sleep(0.6)
    raise RuntimeError(f"{device} did not start recording")


def _stop_real_recording(process: subprocess.Popen | None):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    process.wait(timeout=15)


def _record(feetech, video_id: int | None, real_recording: list):
    arm = SoArm100(show_viewer=True, fps=FPS, should_start=False, step_handler=feetech)
    genesis = arm.genesis
    genesis.start()
    fixed_camera = _add_fixed_camera(genesis.scene)
    ball = genesis.scene.add_entity(
        gs.morphs.Sphere(radius=BALL_RADIUS),
        surface=gs.surfaces.Rough(color=(0.2, 0.45, 0.95)),
        visualize_contact=False,
    )
    genesis.build()
    entity = genesis.entity
    preset = torch.tensor(arm.preset_qpos(PRESET), dtype=torch.float32)
    wrist_idx = int(entity.get_joint("Wrist_Roll").idx_local)
    pitch_idx = int(entity.get_joint("Pitch").idx_local)
    wrist_min, wrist_max = _dof_limits(entity.get_dofs_limit(), wrist_idx)
    pitch_min, pitch_max = _dof_limits(entity.get_dofs_limit(), pitch_idx)
    right = _pose_for_wrist(preset, wrist_idx, pitch_idx, wrist_max, float(preset[pitch_idx]), wrist_min, wrist_max)
    left = _pose_for_wrist(preset, wrist_idx, pitch_idx, wrist_min, float(preset[pitch_idx]), wrist_min, wrist_max)
    print(
        f"pitch right={float(right[pitch_idx]):.3f} left={float(left[pitch_idx]):.3f} "
        f"limits=[{pitch_min:.3f}, {pitch_max:.3f}]",
        flush=True,
    )
    camera_T = arm.camera_offset()
    visible, marker = _always_visible(
        entity, genesis.link, preset, wrist_idx, pitch_idx, camera_T, wrist_min, wrist_max
    )
    print(
        f"always_visible={len(visible)} marker=({float(marker[0]):.3f}, {float(marker[1]):.3f})",
        flush=True,
    )
    if len(visible):
        low = visible[:, :2].amin(dim=0)
        high = visible[:, :2].amax(dim=0)
        print(
            f"patch x=[{float(low[0]):.3f}, {float(high[0]):.3f}] "
            f"y=[{float(low[1]):.3f}, {float(high[1]):.3f}]",
            flush=True,
        )
    if len(visible):
        genesis.scene.draw_debug_spheres(visible, radius=0.008, color=(0.15, 0.9, 0.35, 0.9))
    genesis.scene.draw_debug_sphere(marker, radius=0.014, color=(0.95, 0.85, 0.15, 1.0))
    ball_center = visible[:, :2].mean(dim=0) if len(visible) else marker[:2]
    placed = torch.tensor([float(ball_center[0]), float(ball_center[1]), BALL_RADIUS])
    ball.set_pos(placed.reshape(1, 3), zero_velocity=True)
    for _ in range(60):
        genesis.step()
    ball_start = ball.get_pos().detach().reshape(-1)[:3].clone()
    settle = float(torch.linalg.norm(ball_start - placed))
    print(
        f"ball=({float(ball_start[0]):.3f}, {float(ball_start[1]):.3f}, {float(ball_start[2]):.3f}) "
        f"radius={BALL_RADIUS:.3f} settle={settle:.4f}",
        flush=True,
    )

    outline = []
    ray = {"line": None}
    hits = {"steps": 0, "max_force": 0.0, "links": {}}

    def show(angle: float):
        qpos = _pose_for_wrist(preset, wrist_idx, pitch_idx, angle, float(preset[pitch_idx]), wrist_min, wrist_max)
        _command(entity, qpos)
        _show_camera_ray(genesis, camera_T, ball, ray)
        genesis.step()
        _show_footprint(genesis, genesis.link, camera_T, outline)
        _note_ball_hit(ball, entity, hits)

    home = math.pi / 2
    n_pause = max(1, round(PAUSE_SECONDS * FPS))
    n_hold = max(1, round(HOLD_SECONDS * FPS))
    FIXED_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fixed_camera.start_recording(save_to_filename=str(FIXED_OUTPUT), fps=FPS)
    genesis.side_camera.start_recording(save_to_filename=str(SIDE_OUTPUT), fps=FPS)
    genesis.link_camera.start_recording(save_to_filename=str(MOBILE_OUTPUT), fps=FPS)
    try:
        show(home)
        for _ in range(n_pause):
            show(home)
        if video_id is not None:
            real_recording[0] = _start_real_recording(video_id, REAL_OUTPUT)
        for angle in _wrist_targets(wrist_min, wrist_max):
            show(float(angle))
        for _ in range(n_hold):
            show(home)
        _stop_real_recording(real_recording[0])
        if video_id is not None:
            print(REAL_OUTPUT.resolve())
    finally:
        fixed_camera.stop_recording()
        genesis.side_camera.stop_recording()
        genesis.link_camera.stop_recording()
        print(FIXED_OUTPUT.resolve(), flush=True)
        print(SIDE_OUTPUT.resolve(), flush=True)
        print(MOBILE_OUTPUT.resolve(), flush=True)
    ball_end = ball.get_pos().detach().reshape(-1)[:3]
    drift = float(torch.linalg.norm(ball_end - ball_start))
    print(
        f"ball_collision_steps={hits['steps']} max_force={hits['max_force']:.4f} "
        f"drift={drift:.4f} end=({float(ball_end[0]):.3f}, {float(ball_end[1]):.3f}, {float(ball_end[2]):.3f}) "
        f"links={hits['links']}",
        flush=True,
    )
    print("Holding the viewer. Close the window to stop.")
    while True:
        show(home)


def _note_ball_hit(ball, arm, hits):
    contacts = ball.get_contacts(with_entity=arm)
    link_a = contacts["link_a"]
    if link_a.numel() == 0:
        return
    links = ball._solver.links
    forces = torch.linalg.norm(contacts["force_b"], dim=-1)
    counted = False
    ball_end = ball.link_start + ball.n_links
    arm_end = arm.link_start + arm.n_links
    for index in range(int(link_a.shape[0])):
        a = int(link_a[index])
        b = int(contacts["link_b"][index])
        other = b if ball.link_start <= a < ball_end else a
        if not (arm.link_start <= other < arm_end):
            continue
        counted = True
        force = float(forces[index])
        name = links[other].name
        hits["max_force"] = max(hits["max_force"], force)
        hits["links"][name] = max(hits["links"].get(name, 0.0), force)
    if counted:
        hits["steps"] += 1


def _show_camera_ray(genesis, camera_T, ball, ray):
    """Keep one line from the mobile camera to the ball. The debug camera draws it."""
    origin, _direction = _camera_ray(genesis.link, camera_T)
    target = ball.get_pos().detach().reshape(-1)[:3]
    if ray["line"] is not None:
        genesis.scene.clear_debug_object(ray["line"])
    ray["line"] = genesis.scene.draw_debug_line(
        origin, target, radius=0.0015, color=(0.35, 0.7, 1.0, 0.95)
    )


def _add_fixed_camera(scene):
    """Side-view camera that draws debug markers, including the ray to the ball."""
    inches = Configuration.INCHES_TO_METERS
    return scene.add_camera(
        res=Configuration.VGA,
        pos=(0, -30 * inches, 3.25 * inches),
        lookat=(0, 0, 0),
        fov=60,
        debug=True,
    )


def _tcp_position(link):
    return _world_point(link, SoArm100.TCP_OFFSET)


def _show_tcp(marker, link):
    marker.set_pos(_tcp_position(link).detach().reshape(1, 3))


def _world_point(link, local):
    rotation = gu.quat_to_R(_link_quat(link).reshape(1, 4))[0]
    offset = torch.as_tensor(local, dtype=rotation.dtype, device=rotation.device)
    return _link_pos(link) + rotation @ offset


def _orbit_down(camera_T, height: float):
    """Jaw-frame direction from the tool center through the ground point on the optical axis."""
    camera_T = torch.as_tensor(camera_T, dtype=torch.float32)
    look = -camera_T[:3, 2]
    look = look / torch.linalg.norm(look)
    tcp = torch.tensor(SoArm100.TCP_OFFSET, dtype=torch.float32)
    offset = camera_T[:3, 3] - tcp
    slope = 2 * float(torch.dot(offset, look))
    constant = float(torch.dot(offset, offset) - height * height)
    distance = (-slope + math.sqrt(slope * slope - 4 * constant)) / 2
    direction = offset + distance * look
    return direction / torch.linalg.norm(direction)


def _orbit_rotation(down, yaw: float):
    """Rotate the jaw about the world vertical through the tool center, aiming the camera downward."""
    down = down / torch.linalg.norm(down)
    reference = torch.tensor([1.0, 0.0, 0.0], dtype=down.dtype)
    if abs(float(torch.dot(down, reference))) > 0.9:
        reference = torch.tensor([0.0, 1.0, 0.0], dtype=down.dtype)
    side = torch.cross(down, reference, dim=0)
    side = side / torch.linalg.norm(side)
    forward = torch.cross(down, side, dim=0)
    horizontal = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], dtype=down.dtype)
    world_down = torch.tensor([0.0, 0.0, -1.0], dtype=down.dtype)
    outward = torch.cross(world_down, horizontal, dim=0)
    jaw = torch.column_stack((side, forward, down))
    world = torch.column_stack((horizontal, outward, world_down))
    return world @ jaw.T


def _rotation_quat(rotation):
    return gu.R_to_quat(rotation.reshape(1, 3, 3)).reshape(4)


def _solve_orbit(entity, link, seed, jaw_idx, jaw_angle, pivot, rotation, n_envs):
    """Hold the jaw opening and put the tool center on the pivot with the orbit orientation."""
    free = [index for index in range(int(seed.numel())) if index != jaw_idx]
    pos = pivot.detach().to(dtype=torch.float32).reshape(3)
    quat = _rotation_quat(rotation).to(dtype=torch.float32)
    if n_envs > 0:
        pos = pos.reshape(1, 3)
        quat = quat.reshape(1, 4)
    solved, _error = entity.inverse_kinematics(
        link=link,
        pos=pos,
        quat=quat,
        local_point=torch.tensor(SoArm100.TCP_OFFSET, dtype=torch.float32),
        init_qpos=seed,
        respect_joint_limit=True,
        dofs_idx_local=free,
        max_samples=8,
        max_solver_iters=40,
        return_error=True,
    )
    solved = solved.reshape(-1)[: seed.numel()].to(dtype=seed.dtype).clone()
    lower, upper = entity.get_dofs_limit()
    lower = torch.as_tensor(lower, dtype=solved.dtype, device=solved.device).reshape(-1)
    upper = torch.as_tensor(upper, dtype=solved.dtype, device=solved.device).reshape(-1)
    solved = torch.clamp(solved, lower, upper)
    solved[jaw_idx] = jaw_angle
    return solved


def _orbit_errors(entity, link, qpos, camera_T, pivot, rotation):
    origin, quat = _fk_link(entity, link, qpos)
    actual = gu.quat_to_R(quat.reshape(1, 4))[0]
    tcp = origin + actual @ torch.tensor(SoArm100.TCP_OFFSET, dtype=actual.dtype)
    shift = float(torch.linalg.norm(tcp - pivot.to(dtype=tcp.dtype)))
    camera_T = torch.as_tensor(camera_T, dtype=actual.dtype)
    camera = origin + actual @ camera_T[:3, 3]
    look = actual @ (-camera_T[:3, 2])
    look = look / torch.linalg.norm(look)
    ground = pivot.detach().to(dtype=look.dtype).clone()
    ground[2] = 0
    miss = _ray_miss(camera, look, ground)
    target = _rotation_quat(rotation).to(dtype=quat.dtype)
    turn = abs(float(torch.dot(quat, target)))
    turn = min(1.0, max(-1.0, turn))
    rotation_error = 2 * math.acos(turn)
    return shift, miss, rotation_error


def _yaw_span(entity, link, seed, jaw_idx, jaw_angle, camera_T, pivot, down, n_envs):
    """Yaw interval about the settled tool center that keeps its (x, y) and the camera aim."""
    rotation = _orbit_rotation(down, 0.0)
    qpos = _solve_orbit(entity, link, seed, jaw_idx, jaw_angle, pivot, rotation, n_envs)
    qpos = _project_orbit(entity, link, qpos, jaw_idx, jaw_angle, camera_T, float(pivot[0]), float(pivot[1]))
    _error, shift, _miss, _height, _yaw = _orbit_residual(
        entity, link, qpos, camera_T, float(pivot[0]), float(pivot[1])
    )
    tcp, _camera, _look, yaw = _jaw_state(entity, link, qpos, camera_T)
    ground_x, ground_y = float(tcp[0]), float(tcp[1])
    qpos = _project_orbit(entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y)
    _error, shift, miss, height, yaw = _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y)
    if shift > RAY_MISS_LIMIT or miss > RAY_MISS_LIMIT or height < MIN_TCP_Z:
        return None

    def walk(sign: int, yaw: float, qpos):
        for _ in range(40):
            solved = _nudge_yaw(
                entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y, sign, math.radians(3)
            )
            _error, shift, miss, height, nxt = _orbit_residual(
                entity, link, solved, camera_T, ground_x, ground_y
            )
            moved = ((nxt - yaw + math.pi) % (2 * math.pi) - math.pi) * sign
            if shift > RAY_MISS_LIMIT or miss > RAY_MISS_LIMIT or height < MIN_TCP_Z or moved < math.radians(0.5):
                break
            yaw, qpos = nxt, solved
        return yaw, qpos

    start, _start_qpos = walk(-1, yaw, qpos.clone())
    end, _end_qpos = walk(1, yaw, qpos.clone())
    low_qpos = _reach_yaw(
        entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y, start
    )
    return start, end, low_qpos, ground_x, ground_y


def _yaw_schedule(yaw_start: float, yaw_end: float) -> torch.Tensor:
    """From the high side out to the low limit, then back."""
    full = max(yaw_end - yaw_start, 1e-6)

    def samples(a: float, b: float) -> int:
        return max(2, round(abs(b - a) / full * SWEEP_SECONDS * FPS))

    outward = torch.linspace(yaw_end, yaw_start, samples(yaw_end, yaw_start))
    back = torch.linspace(yaw_start, yaw_end, samples(yaw_start, yaw_end))[1:]
    return torch.cat((outward, back))


def _reach_yaw(entity, link, seed, jaw_idx, jaw_angle, camera_T, ground_x, ground_y, target_yaw):
    """Step toward a yaw until the jaw is there or the step stops moving."""
    qpos = seed
    yaw = target_yaw
    for _ in range(40):
        qpos = _track_yaw(entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y, target_yaw)
        _error, _shift, _miss, _height, yaw = _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y)
        if abs((yaw - target_yaw + math.pi) % (2 * math.pi) - math.pi) < math.radians(0.2):
            break
    return qpos


def _track_yaw(entity, link, seed, jaw_idx, jaw_angle, camera_T, ground_x, ground_y, target_yaw):
    """Move toward one yaw while the tool center (x, y) and the camera aim stay fixed."""
    qpos = _project_orbit(entity, link, seed, jaw_idx, jaw_angle, camera_T, ground_x, ground_y)
    _error, _shift, _miss, _height, yaw = _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y)
    delta = (target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
    if abs(delta) < 1e-3:
        return qpos
    return _nudge_yaw(
        entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y, math.copysign(1, delta), abs(delta)
    )


def _project_wrist(entity, link, seed, jaw_idx, jaw_angle, wrist_idx, wrist, camera_T, ground_x, ground_y):
    """Aim the camera with Wrist_Roll held at one angle."""
    qpos = seed.clone()
    qpos[wrist_idx] = float(wrist)
    qpos[jaw_idx] = jaw_angle
    lower, upper = _arm_limits(entity)
    free = [index for index in range(int(qpos.numel())) if index not in (jaw_idx, wrist_idx)]
    for _ in range(16):
        error, _shift, _miss, _height, _yaw = _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y)
        if float(torch.linalg.norm(error)) < 5e-4:
            break
        jacobian = torch.zeros((4, len(free)), dtype=torch.float32)
        for column, joint in enumerate(free):
            bumped = qpos.clone()
            bumped[joint] = float(bumped[joint]) + 1e-4
            bumped_error = _orbit_residual(entity, link, bumped, camera_T, ground_x, ground_y)[0]
            jacobian[:, column] = (bumped_error - error) / 1e-4
        gram = jacobian @ jacobian.T + 1e-3 * torch.eye(4)
        step = (jacobian.T @ torch.linalg.solve(gram, -error)).clamp(-0.15, 0.15)
        qpos = _apply_step(qpos, free, step, lower, upper, jaw_idx, jaw_angle)
        qpos[wrist_idx] = float(wrist)
    return qpos


def _project_orbit(entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y):
    lower, upper = _arm_limits(entity)
    free = _free_joints(qpos, jaw_idx)
    for _ in range(8):
        error, _shift, _miss, _height, _yaw = _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y)
        if float(torch.linalg.norm(error)) < 5e-4:
            break
        jacobian = _orbit_jacobian(entity, link, qpos, jaw_idx, camera_T, ground_x, ground_y, free)
        gram = jacobian @ jacobian.T + 1e-4 * torch.eye(4)
        step = (jacobian.T @ torch.linalg.solve(gram, -error)).clamp(-0.12, 0.12)
        qpos = _apply_step(qpos, free, step, lower, upper, jaw_idx, jaw_angle)
    return qpos


def _nudge_yaw(entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y, sign, amount):
    lower, upper = _arm_limits(entity)
    free = _free_joints(qpos, jaw_idx)
    error, _shift, _miss, _height, _yaw = _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y)
    jacobian, yaw_jacobian = _orbit_jacobian(
        entity, link, qpos, jaw_idx, camera_T, ground_x, ground_y, free, with_yaw=True
    )
    gram = jacobian @ jacobian.T + 1e-3 * torch.eye(4)
    projector = torch.eye(len(free)) - jacobian.T @ torch.linalg.solve(gram, jacobian)
    direction = projector @ yaw_jacobian
    scale = float(direction @ yaw_jacobian)
    if abs(scale) < 1e-6:
        return qpos
    step = (direction * (sign * amount / scale)).clamp(-0.12, 0.12)
    qpos = _apply_step(qpos, free, step, lower, upper, jaw_idx, jaw_angle)
    return _project_orbit(entity, link, qpos, jaw_idx, jaw_angle, camera_T, ground_x, ground_y)


def _orbit_jacobian(entity, link, qpos, jaw_idx, camera_T, ground_x, ground_y, free, with_yaw=False):
    error, _shift, _miss, _height, yaw = _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y)
    jacobian = torch.zeros((4, len(free)), dtype=torch.float32)
    yaw_jacobian = torch.zeros(len(free), dtype=torch.float32)
    for column, joint in enumerate(free):
        bumped = qpos.clone()
        bumped[joint] = float(bumped[joint]) + 1e-4
        bumped_error, _shift, _miss, _height, bumped_yaw = _orbit_residual(
            entity, link, bumped, camera_T, ground_x, ground_y
        )
        jacobian[:, column] = (bumped_error - error) / 1e-4
        yaw_jacobian[column] = (bumped_yaw - yaw) / 1e-4
    if with_yaw:
        return jacobian, yaw_jacobian
    return jacobian


def _orbit_residual(entity, link, qpos, camera_T, ground_x, ground_y):
    tcp, camera, look, yaw = _jaw_state(entity, link, qpos, camera_T)
    desired = torch.stack(
        (
            torch.as_tensor(ground_x, dtype=camera.dtype) - camera[0],
            torch.as_tensor(ground_y, dtype=camera.dtype) - camera[1],
            -camera[2],
        )
    )
    desired = desired / torch.linalg.norm(desired)
    aim = torch.cross(look, desired, dim=0)
    error = torch.stack((tcp[0] - ground_x, tcp[1] - ground_y, aim[0], aim[1]))
    shift = math.hypot(float(tcp[0]) - ground_x, float(tcp[1]) - ground_y)
    ground = torch.stack(
        (
            torch.as_tensor(ground_x, dtype=look.dtype),
            torch.as_tensor(ground_y, dtype=look.dtype),
            torch.zeros((), dtype=look.dtype),
        )
    )
    return error, shift, _ray_miss(camera, look, ground), float(tcp[2]), yaw


def _jaw_state(entity, link, qpos, camera_T):
    origin, quat = _fk_link(entity, link, qpos)
    rotation = gu.quat_to_R(quat.reshape(1, 4))[0]
    anchor, look_local = _camera_locals(camera_T)
    tcp = origin + rotation @ torch.tensor(SoArm100.TCP_OFFSET, dtype=rotation.dtype)
    camera = origin + rotation @ anchor.to(dtype=rotation.dtype)
    look = rotation @ look_local.to(dtype=rotation.dtype)
    look = look / torch.linalg.norm(look)
    side = rotation[:, 0]
    return tcp, camera, look, math.atan2(float(side[1]), float(side[0]))


def _camera_locals(camera_T):
    camera_T = torch.as_tensor(camera_T, dtype=torch.float32)
    look = -camera_T[:3, 2]
    return camera_T[:3, 3], look / torch.linalg.norm(look)


def _free_joints(qpos, jaw_idx):
    return [index for index in range(int(qpos.numel())) if index != jaw_idx]


def _arm_limits(entity):
    lower, upper = entity.get_dofs_limit()
    return torch.as_tensor(lower).reshape(-1), torch.as_tensor(upper).reshape(-1)


def _apply_step(qpos, free, step, lower, upper, jaw_idx, jaw_angle):
    qpos = qpos.clone()
    for column, joint in enumerate(free):
        qpos[joint] = qpos[joint] + step[column]
    qpos = torch.clamp(qpos, lower, upper)
    qpos[jaw_idx] = jaw_angle
    return qpos


def _fk_link(entity, link, qpos):
    joints = qpos.detach().to(dtype=torch.float32).reshape(-1)
    if int(entity._solver.n_envs) > 0:
        joints = joints.reshape(1, -1)
    pos, quat = entity.forward_kinematics(joints, links_idx_local=[int(link.idx_local)])
    return pos.reshape(-1, 3)[-1], quat.reshape(-1, 4)[-1]


def _ray_miss(origin, direction, point) -> float:
    offset = point.to(dtype=direction.dtype, device=direction.device) - origin
    return float(torch.linalg.norm(torch.cross(offset, direction, dim=0)))


def _drop_focus(genesis, camera_T, focus):
    """Leave the camera ray's hit on the table, and keep one line for the current ray."""
    origin, direction = _camera_ray(genesis.link, camera_T)
    hit = _table_hit(origin, direction)
    if hit is None:
        return
    if focus["ray"] is not None:
        genesis.scene.clear_debug_object(focus["ray"])
    focus["ray"] = genesis.scene.draw_debug_line(
        origin, hit, radius=0.0015, color=(0.95, 0.75, 0.1, 0.9)
    )
    previous = focus["last"]
    if previous is not None and float(torch.linalg.norm(hit - previous)) < 0.001:
        return
    sphere_pos = hit.detach().clone()
    sphere_pos[2] = TRACE_RADIUS
    genesis.scene.draw_debug_sphere(sphere_pos, radius=TRACE_RADIUS, color=(0.95, 0.75, 0.1, 1.0))
    focus["last"] = hit.detach().clone()
    focus["count"] += 1


def _camera_ray(link, camera_T):
    rotation = gu.quat_to_R(_link_quat(link).reshape(1, 4))[0]
    camera_T = torch.as_tensor(camera_T, dtype=rotation.dtype, device=rotation.device)
    origin = _link_pos(link) + rotation @ camera_T[:3, 3]
    # Genesis cameras look along -Z of the offset rotation.
    direction = rotation @ (-camera_T[:3, 2])
    return origin, direction / torch.linalg.norm(direction)


def _table_hit(origin, direction):
    if float(direction[2]) >= -1e-6:
        return None
    distance = -float(origin[2]) / float(direction[2])
    if distance <= 0:
        return None
    return origin + distance * direction


def _link_pos(link):
    return link.get_pos().reshape(-1)[:3]


def _link_quat(link):
    return link.get_quat().reshape(-1)[:4]


def _command(entity, qpos: torch.Tensor):
    entity.control_dofs_position(qpos)
    entity.set_dofs_position(qpos)


def _dof_limits(limits, index: int) -> tuple[float, float]:
    lower, upper = limits
    lower = torch.as_tensor(lower).reshape(-1)
    upper = torch.as_tensor(upper).reshape(-1)
    return float(lower[index]), float(upper[index])


def _pose_for_wrist(base, wrist_idx, pitch_idx, angle, pitch_value, wrist_min, wrist_max):
    """Center preset, with this wrist angle and a pitch lift only where the jaw would meet the table."""
    qpos = base.clone()
    qpos[wrist_idx] = float(angle)
    if angle < CLEAR_WRIST and wrist_min < CLEAR_WRIST:
        qpos[pitch_idx] = pitch_value - CLEAR_PITCH * (CLEAR_WRIST - angle) / (CLEAR_WRIST - wrist_min)
    elif angle > CLEAR_WRIST_HIGH and wrist_max > CLEAR_WRIST_HIGH:
        qpos[pitch_idx] = pitch_value - CLEAR_PITCH * (angle - CLEAR_WRIST_HIGH) / (wrist_max - CLEAR_WRIST_HIGH)
    return qpos


def _wrist_targets(wrist_min: float, wrist_max: float) -> torch.Tensor:
    """Full joint range, starting and ending at +π/2: up to the high stop, down to the low stop, back."""
    home = math.pi / 2
    span = max(wrist_max - wrist_min, 1e-6)

    def count(start: float, end: float) -> int:
        return max(2, round(abs(end - start) / span * 8.0 * FPS))

    outward = torch.linspace(home, wrist_max, count(home, wrist_max))
    across = torch.linspace(wrist_max, wrist_min, count(wrist_max, wrist_min))[1:]
    back = torch.linspace(wrist_min, home, count(wrist_min, home))[1:]
    return torch.cat((outward, across, back))


def _camera_frame(link, camera_T):
    rotation = gu.quat_to_R(_link_quat(link).reshape(1, 4))[0]
    camera_T = torch.as_tensor(camera_T, dtype=rotation.dtype, device=rotation.device)
    origin = _link_pos(link) + rotation @ camera_T[:3, 3]
    return origin, rotation @ camera_T[:3, :3]


def _image_uv(origin, rotation, points, half_x: float, half_y: float):
    local = (points - origin) @ rotation
    depth = -local[:, 2]
    front = depth > 0.02
    u = local[:, 0] / depth.clamp_min(1e-6) / half_x
    v = local[:, 1] / depth.clamp_min(1e-6) / half_y
    return u, v, front


def _footprint_corners(link, camera_T):
    """Table corners of the camera image. None when a corner ray misses the table."""
    vertical = math.radians(60)
    aspect = Configuration.VGA[0] / Configuration.VGA[1]
    half_y = math.tan(vertical / 2)
    half_x = half_y * aspect
    origin, rotation = _camera_frame(link, camera_T)
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        direction = rotation @ torch.tensor([sx * half_x, sy * half_y, -1.0], dtype=origin.dtype)
        direction = direction / torch.linalg.norm(direction)
        hit = _table_hit(origin, direction)
        if hit is None or float(torch.linalg.norm(hit - origin)) > 3.0:
            return None
        hit = hit.detach().clone()
        hit[2] = 0.004
        corners.append(hit)
    return corners


def _show_footprint(genesis, link, camera_T, outline: list):
    for node in outline:
        genesis.scene.clear_debug_object(node)
    outline.clear()
    corners = _footprint_corners(link, camera_T)
    if corners is None:
        return
    color = (0.25, 0.75, 1.0, 0.95)
    for index in range(4):
        outline.append(
            genesis.scene.draw_debug_line(corners[index], corners[(index + 1) % 4], radius=0.0015, color=color)
        )


def _load_tris(names: tuple[str, ...]) -> torch.Tensor:
    root = Path(__file__).resolve().parents[1] / "src/slobot/config/trs_so_arm100/assets"
    chunks = []
    for name in names:
        data = (root / name).read_bytes()
        count = struct.unpack_from("<I", data, 80)[0]
        verts = []
        for index in range(count):
            nums = struct.unpack_from("<12f", data, 84 + index * 50)
            verts.extend((nums[3:6], nums[6:9], nums[9:12]))
        chunks.append(torch.tensor(verts, dtype=torch.float32).reshape(-1, 3, 3))
    return torch.cat(chunks)


def _ray_hits(origin, targets, tris) -> torch.Tensor:
    """True where the segment from the camera to the table point meets a triangle first."""
    if len(targets) == 0:
        return torch.zeros(0, dtype=torch.bool)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    edge_1 = v1 - v0
    edge_2 = v2 - v0
    dest = targets - origin
    distance = dest.norm(dim=-1).clamp_min(1e-8)
    direction = dest / distance[:, None]
    offset = origin - v0
    cross_edge = torch.cross(offset, edge_1, dim=-1)
    cross_dir = torch.cross(direction[:, None, :], edge_2[None, :, :], dim=-1)
    det = (edge_1 * cross_dir).sum(-1)
    ok = det.abs() > 1e-8
    inv = torch.where(ok, 1.0 / det, torch.zeros_like(det))
    bary_u = (offset * cross_dir).sum(-1) * inv
    bary_v = (direction[:, None, :] * cross_edge).sum(-1) * inv
    along = (edge_2 * cross_edge).sum(-1) * inv
    hit = ok & (bary_u >= 0) & (bary_v >= 0) & (bary_u + bary_v <= 1) & (along > 1e-3)
    hit = hit & (along < distance[:, None] * 0.97)
    return hit.any(dim=-1)


def _world_tris(local, position, rotation):
    return local @ rotation.T + position


def _always_visible(entity, link, preset, wrist_idx, pitch_idx, camera_T, wrist_min, wrist_max):
    """Table points inside the image and clear of both jaws at every wrist angle."""
    vertical = math.radians(60)
    aspect = Configuration.VGA[0] / Configuration.VGA[1]
    half_y = math.tan(vertical / 2)
    half_x = half_y * aspect
    xs = torch.arange(-0.22, 0.22 + 1e-6, 0.015)
    ys = torch.arange(-0.42, -0.08 + 1e-6, 0.015)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
    points = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1), torch.zeros(grid_x.numel())), dim=-1)
    moving = entity.get_link("Moving_Jaw")
    fixed_local = _load_tris(("Fixed_Jaw.stl", "Fixed_Jaw_Collision_1.stl", "Fixed_Jaw_Collision_2.stl"))
    moving_local = _load_tris(
        ("Moving_Jaw.stl", "Moving_Jaw_Collision_1.stl", "Moving_Jaw_Collision_2.stl", "Moving_Jaw_Collision_3.stl")
    )
    inside = torch.ones(len(points), dtype=torch.bool)
    pitch_value = float(preset[pitch_idx])
    samples = torch.linspace(wrist_min, wrist_max, 33)
    for angle in samples:
        _command(entity, _pose_for_wrist(preset, wrist_idx, pitch_idx, float(angle), pitch_value, wrist_min, wrist_max))
        origin, rotation = _camera_frame(link, camera_T)
        horizontal, vertical_uv, front = _image_uv(origin, rotation, points, half_x, half_y)
        inside &= front & (horizontal.abs() < IMAGE_MARGIN) & (vertical_uv.abs() < IMAGE_MARGIN)
    kept = inside.nonzero(as_tuple=False).reshape(-1)
    clear = torch.ones(len(kept), dtype=torch.bool)
    for angle in samples:
        _command(entity, _pose_for_wrist(preset, wrist_idx, pitch_idx, float(angle), pitch_value, wrist_min, wrist_max))
        origin, _rotation = _camera_frame(link, camera_T)
        jaw_rotation = gu.quat_to_R(_link_quat(link).reshape(1, 4))[0]
        moving_rotation = gu.quat_to_R(_link_quat(moving).reshape(1, 4))[0]
        fixed_tris = _world_tris(fixed_local, _link_pos(link), jaw_rotation)
        moving_tris = _world_tris(moving_local, _link_pos(moving), moving_rotation)
        targets = points[kept]
        blocked = _ray_hits(origin, targets, fixed_tris) | _ray_hits(origin, targets, moving_tris)
        clear &= ~blocked
    visible = points[kept][clear].detach().clone()
    visible[:, 2] = 0.008
    home = _pose_for_wrist(preset, wrist_idx, pitch_idx, math.pi / 2, pitch_value, wrist_min, wrist_max)
    _command(entity, home)
    origin, direction = _camera_ray(link, camera_T)
    aim = _table_hit(origin, direction)
    if aim is None:
        aim = torch.tensor([0.0, -0.25, 0.0])
    if len(visible) == 0:
        marker = aim.clone()
    else:
        marker = visible[torch.linalg.norm(visible[:, :2] - aim[:2], dim=-1).argmin()].clone()
    marker = marker.detach().clone()
    marker[2] = 0.014
    print(f"in_image={int(inside.sum())} unoccluded={len(visible)}", flush=True)
    return visible, marker


def _fmt(vector) -> str:
    values = [float(v) for v in vector.reshape(-1)[:3]]
    return "(" + ", ".join(f"{v:.4f}" for v in values) + ")"


if __name__ == "__main__":
    main()
