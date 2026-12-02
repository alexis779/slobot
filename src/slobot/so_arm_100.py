from slobot.robotic_arm import RoboticArm
from slobot.configuration import Configuration

from functools import cached_property

import torch
import genesis.utils.geom as gu

class SoArm100(RoboticArm):
    DOFS = 6

    MODEL_RESOLUTION = 4096

    # the translation vector from the gripper link position to tool center point, in the frame relative to the link
    TCP_OFFSET = [-1.5e-2, -9e-2, 0.5e-2]

    def __init__(self, **kwargs):
        kwargs['mjcf_path'] = Configuration.MJCF_CONFIG
        kwargs['link_name'] = Configuration.MJCF_GRIPPER_LINK_NAME
        kwargs['joint_name'] = Configuration.MJCF_GRIPPER_JOINT_NAME
        self.qpos_map = Configuration.MJCF_QPOS_MAP

        #kwargs['urdf_path'] = Configuration.URDF_CONFIG
        #kwargs['link_name'] = Configuration.URDF_GRIPPER_LINK_NAME
        #kwargs['joint_name'] = Configuration.URDF_GRIPPER_JOINT_NAME
        #self.qpos_map = Configuration.URDF_QPOS_MAP

        kwargs['camera_offset'] = self.camera_offset()

        super().__init__(**kwargs)

    def preset_qpos(self, preset):
        return self.qpos_map[preset]

    def camera_offset(self):
        # FreeCAD datum on the unscaled mount, in millimeters. The line points along the optical axis.
        datum_point_mm = torch.tensor([3.26, 68.81, -0.11])
        datum_axis = torch.tensor([0.0, -0.53, 0.85])

        # Rotation that maps the mount STL onto the jaw frame, then millimeters to meters.
        mesh_rotation = torch.tensor([
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
        ])
        anchor = 0.001 * (mesh_rotation @ datum_point_mm)
        look = mesh_rotation @ datum_axis
        look = look / torch.linalg.norm(look)

        # Genesis cameras look along -Z.
        camera_rotation = SoArm100._rotation_taking_axis_to(torch.tensor([0.0, 0.0, -1.0]), look)
        return gu.trans_R_to_T(anchor, camera_rotation)

    @staticmethod
    def _rotation_taking_axis_to(source, target):
        source = source / torch.linalg.norm(source)
        target = target / torch.linalg.norm(target)
        cross = torch.cross(source, target, dim=0)
        cosine = torch.dot(source, target)
        if cosine < -1.0 + 1e-8:
            axis = torch.tensor([1.0, 0.0, 0.0], dtype=target.dtype)
            if abs(float(source[0])) > 0.9:
                axis = torch.tensor([0.0, 1.0, 0.0], dtype=target.dtype)
            axis = torch.cross(source, axis, dim=0)
            axis = axis / torch.linalg.norm(axis)
            quat = torch.tensor([0.0, axis[0], axis[1], axis[2]], dtype=target.dtype)
        else:
            quat = torch.tensor([1.0 + cosine, cross[0], cross[1], cross[2]], dtype=target.dtype)
            quat = quat / torch.linalg.norm(quat)
        return gu.quat_to_R(quat)

    def draw_camera_datum_debug(self):
        """Draw the camera anchor and the direction the camera looks."""
        camera_T = self.camera_offset()
        anchor = camera_T[:3, 3]
        look = -camera_T[:3, 2]

        link_pos = self.genesis.link.get_pos()
        link_quat = self.genesis.link.get_quat()
        anchor = anchor.to(device=link_pos.device, dtype=link_pos.dtype)
        look = look.to(device=link_pos.device, dtype=link_pos.dtype)

        for env_idx in range(self.genesis.scene.n_envs):
            origin = torch.as_tensor(self.genesis.scene.envs_offset[env_idx], device=link_pos.device, dtype=link_pos.dtype)
            origin = origin + link_pos[env_idx]
            point = origin + gu.transform_by_quat(anchor, link_quat[env_idx])
            direction = gu.transform_by_quat(look, link_quat[env_idx]) * 0.08
            self.genesis.scene.draw_debug_sphere(point, radius=0.004, color=(1.0, 0.85, 0.1, 1.0))
            self.genesis.scene.draw_debug_arrow(point, direction, radius=0.002, color=(0.2, 0.85, 1.0, 1.0))

    @cached_property
    def tcp_offset(self):
        return torch.tensor(SoArm100.TCP_OFFSET)