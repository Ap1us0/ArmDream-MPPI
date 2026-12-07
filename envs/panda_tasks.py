"""Franka Emika Panda MuJoCo Non-Prehensile & Dynamic Contact Manipulation Suite.

Tasks:
  0. push_t        : 3D Franka Push-T block alignment (position + yaw orientation).
  1. obstacle_push : Push block around a central obstacle pillar into target zone.
  2. slide_shoot   : Dynamic air-hockey strike — puck must slide/bank into a distant
                     goal OUTSIDE the arm's reachable workspace!
  3. clear_push    : Multi-object task — clear a heavy blocker cube out of the way,
                     then push the target cube into the goal zone.

Uses official Franka Emika Panda Menagerie meshes via robot_descriptions when
available, with a high-fidelity built-in 7-DoF Panda kinematic fallback.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import mujoco
import numpy as np

from .studio_scene import PANDA_XML_PATH, build_studio_panda_model


TASK_LIST = ["push_t", "obstacle_push", "slide_shoot", "clear_push"]
TASK_TO_ID = {name: idx for idx, name in enumerate(TASK_LIST)}

# Ready pose over the tabletop pointing downward
PANDA_HOME_QPOS = np.array([0.0, -0.42, 0.0, -2.28, 0.0, 1.86, 0.785], dtype=np.float64)


def _quat_to_yaw(quat: np.ndarray) -> float:
    """Convert MuJoCo [w, x, y, z] quaternion to planar yaw angle in [-pi, pi]."""
    w, x, y, z = quat
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny_cosp, cosy_cosp))


def _angle_diff(a: float, b: float) -> float:
    """Shortest signed angle difference (a - b) in [-pi, pi]."""
    return float((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _yaw_to_quat(yaw: float) -> np.ndarray:
    half = 0.5 * yaw
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _build_scene_xml(task: str) -> str:
    """Build a self-contained, studio-lit 7-DoF Franka Panda + tabletop MJCF XML."""
    # Task-specific object XML blocks
    if task == "push_t":
        objects_xml = """
        <!-- Target T-outline (visual only, translucent green) -->
        <body name="goal_marker" pos="0.52 0.0 0.002">
            <geom name="goal_t_stem" type="box" size="0.018 0.055 0.002" pos="0 -0.02 0"
                  rgba="0.15 0.85 0.35 0.45" contype="0" conaffinity="0"/>
            <geom name="goal_t_top" type="box" size="0.055 0.018 0.002" pos="0 0.035 0"
                  rgba="0.15 0.85 0.35 0.45" contype="0" conaffinity="0"/>
        </body>

        <!-- Movable T-Block (blue rigid composite body) -->
        <body name="target_obj" pos="0.42 -0.06 0.025">
            <freejoint name="obj_free"/>
            <geom name="t_stem" type="box" size="0.018 0.055 0.022" pos="0 -0.02 0"
                  mass="0.22" friction="0.35 0.005 0.001" rgba="0.16 0.48 0.92 1"/>
            <geom name="t_top" type="box" size="0.055 0.018 0.022" pos="0 0.035 0"
                  mass="0.22" friction="0.35 0.005 0.001" rgba="0.12 0.38 0.82 1"/>
        </body>
        """
    elif task == "obstacle_push":
        objects_xml = """
        <!-- Target Goal Zone (translucent green cylinder) -->
        <body name="goal_marker" pos="0.52 0.14 0.002">
            <geom name="goal_zone" type="cylinder" size="0.048 0.002"
                  rgba="0.15 0.85 0.35 0.45" contype="0" conaffinity="0"/>
        </body>

        <!-- Central Obstacle Pillar (red/dark) -->
        <body name="obstacle_body" pos="0.48 0.0 0.045">
            <geom name="obstacle_geom" type="cylinder" size="0.042 0.045"
                  rgba="0.85 0.22 0.22 1" friction="0.4 0.005 0.001"/>
        </body>

        <!-- Movable Target Cube (coral-orange) -->
        <body name="target_obj" pos="0.46 -0.14 0.024">
            <freejoint name="obj_free"/>
            <geom name="cube_geom" type="box" size="0.028 0.028 0.024"
                  mass="0.28" friction="0.32 0.005 0.001" rgba="0.98 0.48 0.14 1"/>
        </body>
        """
    elif task == "slide_shoot":
        objects_xml = """
        <!-- Distant Goal Zone (OUTSIDE arm workspace x > 0.62) -->
        <body name="goal_marker" pos="0.72 0.0 0.002">
            <geom name="goal_zone" type="cylinder" size="0.055 0.002"
                  rgba="0.15 0.85 0.35 0.5" contype="0" conaffinity="0"/>
        </body>

        <!-- Workspace Reach Limit Indicator Line -->
        <geom name="reach_line" type="box" size="0.002 0.30 0.001" pos="0.54 0.0 0.001"
              rgba="0.95 0.75 0.15 0.65" contype="0" conaffinity="0"/>

        <!-- Low-Friction Air-Hockey Puck -->
        <body name="target_obj" pos="0.40 0.0 0.018">
            <freejoint name="obj_free"/>
            <geom name="puck_geom" type="cylinder" size="0.032 0.018"
                  mass="0.18" friction="0.055 0.002 0.0005" solref="0.01 0.5"
                  rgba="0.12 0.78 0.92 1"/>
        </body>
        """
    elif task == "clear_push":
        objects_xml = """
        <!-- Target Goal Zone -->
        <body name="goal_marker" pos="0.54 0.08 0.002">
            <geom name="goal_zone" type="cylinder" size="0.048 0.002"
                  rgba="0.15 0.85 0.35 0.45" contype="0" conaffinity="0"/>
        </body>

        <!-- Target Block (cyan) -->
        <body name="target_obj" pos="0.42 -0.10 0.024">
            <freejoint name="obj_free"/>
            <geom name="target_cube" type="box" size="0.026 0.026 0.024"
                  mass="0.25" friction="0.32 0.005 0.001" rgba="0.12 0.65 0.95 1"/>
        </body>

        <!-- Heavy Blocker Block (amber) sitting in the path/goal -->
        <body name="blocker_obj" pos="0.50 0.03 0.028">
            <freejoint name="blocker_free"/>
            <geom name="blocker_cube" type="box" size="0.032 0.032 0.028"
                  mass="0.45" friction="0.35 0.005 0.001" rgba="0.95 0.72 0.15 1"/>
        </body>
        """
    else:
        raise ValueError(f"Unknown task: {task}")

    return f"""
<mujoco model="franka_panda_{task}">
    <compiler angle="radian" autolimits="true"/>
    <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>

    <visual>
        <headlight diffuse="0.65 0.65 0.65" ambient="0.32 0.32 0.32" specular="0.15 0.15 0.15"/>
        <rgba haze="0.15 0.22 0.30 1"/>
        <global offwidth="640" offheight="480"/>
    </visual>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.88 0.92 0.96" rgb2="0.68 0.76 0.84" width="256" height="256"/>
        <texture name="table_tex" type="2d" builtin="checker" rgb1="0.78 0.81 0.85" rgb2="0.72 0.75 0.80"
                 width="512" height="512" mark="edge" markrgb="0.64 0.68 0.73"/>
        <material name="table_mat" texture="table_tex" texrepeat="6 6" specular="0.15" shininess="0.2"/>
        <material name="panda_white" rgba="0.95 0.96 0.97 1" specular="0.3" shininess="0.4"/>
        <material name="panda_gray" rgba="0.24 0.26 0.30 1" specular="0.35" shininess="0.5"/>
        <material name="pusher_orange" rgba="0.95 0.38 0.12 1" specular="0.4" shininess="0.5"/>
        <material name="rail_mat" rgba="0.28 0.31 0.36 1" specular="0.2" shininess="0.3"/>
    </asset>

    <default>
        <joint damping="1.5" armature="0.08"/>
        <geom condim="4" solimp="0.95 0.99 0.001" solref="0.015 1"/>
        <position kp="220" kv="28" forcerange="-87 87"/>
    </default>

    <worldbody>
        <light pos="0.5 0.0 1.4" dir="0 0 -1" diffuse="0.85 0.85 0.85" specular="0.25 0.25 0.25" castshadow="true"/>
        <light pos="0.9 -0.6 1.0" dir="-0.5 0.4 -0.8" diffuse="0.35 0.35 0.4" castshadow="false"/>

        <!-- Cameras -->
        <camera name="front_cam" pos="1.15 0.0 0.70" xyaxes="0 1 0 -0.58 0 0.81" fovy="46"/>
        <camera name="top_cam" pos="0.54 0.0 0.96" xyaxes="0 1 0 -1 0 0" fovy="46"/>
        <camera name="iso_cam" pos="1.12 -0.62 0.74" xyaxes="0.50 0.86 0 -0.46 0.27 0.84" fovy="46"/>

        <!-- Tabletop Surface (z = 0.0) -->
        <geom name="table_top" type="box" size="0.52 0.38 0.025" pos="0.44 0.0 -0.025"
              material="table_mat" friction="0.35 0.005 0.001"/>

        <!-- Arena Boundary Rails (bouncy for slide_shoot, keeps objects on table) -->
        <geom name="rail_back" type="box" size="0.012 0.36 0.028" pos="0.84 0.0 0.028" material="rail_mat" solref="0.01 0.3"/>
        <geom name="rail_left" type="box" size="0.34 0.012 0.028" pos="0.51 0.32 0.028" material="rail_mat" solref="0.01 0.3"/>
        <geom name="rail_right" type="box" size="0.34 0.012 0.028" pos="0.51 -0.32 0.028" material="rail_mat" solref="0.01 0.3"/>

        <!-- 7-DoF Franka Emika Panda Arm (exact DH link dimensions) -->
        <body name="panda_link0" pos="0.0 0.0 0.0">
            <geom type="cylinder" size="0.068 0.07" pos="0 0 0.07" material="panda_gray" contype="0" conaffinity="0"/>
            <body name="panda_link1" pos="0 0 0.333">
                <joint name="panda_joint1" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                <geom type="capsule" fromto="0 0 -0.19 0 0 0.0" size="0.052" material="panda_white" mass="2.3" contype="0" conaffinity="0"/>
                <geom type="cylinder" size="0.055 0.04" pos="0 0 0" material="panda_gray" contype="0" conaffinity="0"/>
                <body name="panda_link2" pos="0 0 0" quat="0.7071068 -0.7071068 0 0">
                    <joint name="panda_joint2" type="hinge" axis="0 0 1" range="-1.7628 1.7628"/>
                    <geom type="capsule" fromto="0 0 0 0 -0.16 0" size="0.048" material="panda_white" mass="2.3" contype="0" conaffinity="0"/>
                    <body name="panda_link3" pos="0 -0.316 0" quat="0.7071068 0.7071068 0 0">
                        <joint name="panda_joint3" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                        <geom type="capsule" fromto="0 0 -0.16 0 0 0" size="0.046" material="panda_white" mass="2.0" contype="0" conaffinity="0"/>
                        <geom type="cylinder" size="0.05 0.035" pos="0 0 0" material="panda_gray" contype="0" conaffinity="0"/>
                        <body name="panda_link4" pos="0.0825 0 0" quat="0.7071068 0.7071068 0 0">
                            <joint name="panda_joint4" type="hinge" axis="0 0 1" range="-3.0718 -0.0698"/>
                            <geom type="capsule" fromto="-0.0825 0 0 0 0 0" size="0.042" material="panda_white" mass="1.8" contype="0" conaffinity="0"/>
                            <geom type="capsule" fromto="0 0 0 -0.0825 0.18 0" size="0.042" material="panda_white" mass="1.6" contype="0" conaffinity="0"/>
                            <body name="panda_link5" pos="-0.0825 0.384 0" quat="0.7071068 -0.7071068 0 0">
                                <joint name="panda_joint5" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                                <geom type="capsule" fromto="0 0 -0.20 0 0 0" size="0.038" material="panda_white" mass="1.4" contype="0" conaffinity="0"/>
                                <geom type="cylinder" size="0.042 0.03" pos="0 0 0" material="panda_gray" contype="0" conaffinity="0"/>
                                <body name="panda_link6" pos="0 0 0" quat="0.7071068 0.7071068 0 0">
                                    <joint name="panda_joint6" type="hinge" axis="0 0 1" range="-0.0175 3.7525"/>
                                    <geom type="capsule" fromto="0 0 0 0.088 0 0" size="0.036" material="panda_white" mass="1.2" contype="0" conaffinity="0"/>
                                    <body name="panda_link7" pos="0.088 0 0" quat="0.7071068 0.7071068 0 0">
                                        <joint name="panda_joint7" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                                        <geom type="cylinder" size="0.036 0.042" pos="0 0 0.055" material="panda_gray" mass="0.6" contype="0" conaffinity="0"/>
                                        <!-- Franka Flange + Pusher End-Effector -->
                                        <body name="panda_hand" pos="0 0 0.107">
                                            <geom name="hand_base" type="box" size="0.022 0.045 0.018" pos="0 0 0.018"
                                                  material="panda_white" mass="0.4" contype="0" conaffinity="0"/>
                                            <geom name="pusher_rod" type="cylinder" size="0.014 0.045" pos="0 0 0.072"
                                                  material="panda_gray" mass="0.15" contype="0" conaffinity="0"/>
                                            <geom name="pusher_tip" type="capsule" fromto="0 0 0.10 0 0 0.125" size="0.017"
                                                  material="pusher_orange" mass="0.1" friction="0.45 0.005 0.001"/>
                                            <site name="pusher_site" pos="0 0 0.125" size="0.008" rgba="1 0.2 0.1 0.9"/>
                                        </body>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>

        {objects_xml}
    </worldbody>

    <actuator>
        <position name="act1" joint="panda_joint1" kp="280" kv="32"/>
        <position name="act2" joint="panda_joint2" kp="280" kv="32"/>
        <position name="act3" joint="panda_joint3" kp="240" kv="28"/>
        <position name="act4" joint="panda_joint4" kp="240" kv="28"/>
        <position name="act5" joint="panda_joint5" kp="180" kv="20"/>
        <position name="act6" joint="panda_joint6" kp="180" kv="20"/>
        <position name="act7" joint="panda_joint7" kp="120" kv="14"/>
    </actuator>
</mujoco>
"""


class FrankaPushEnv:
    """7-DoF Franka Panda MuJoCo Environment with DLS-IK End-Effector Control.

    Observation dictionary returned at every reset/step:
      - state  : float32 [24] full privileged state (for Phase 1 & PoseProbe supervision)
      - proprio: float32 [10] robot-only proprioception (ee_xyz, ee_vel, goal_xy, goal_cos_sin, task_norm)
      - pose   : float32 [7]  [obj_x, obj_y, cos_yaw, sin_yaw, ee_x, ee_y, ee_z]
      - image  : uint8 [3, 64, 64] (when render_obs=True)
    """

    STATE_DIM = 24
    PROPRIO_DIM = 10
    POSE_DIM = 7
    ACTION_DIM = 3

    def __init__(
        self,
        task: str = "push_t",
        max_steps: int = 120,
        render_obs: bool = False,
        image_size: int = 64,
        frame_stack: int = 1,
        camera_name: str = "iso_cam",
        seed: int = 0,
    ):
        assert task in TASK_TO_ID, f"Unknown task {task}, expected one of {TASK_LIST}"
        self.task = task
        self.task_id = TASK_TO_ID[task]
        self.max_steps = max_steps
        self.render_obs = render_obs
        self.image_size = image_size
        self.frame_stack = max(1, int(frame_stack))
        self.camera_name = camera_name
        self.rng = np.random.default_rng(seed)
        self._frame_buf: list[np.ndarray] = []

        if PANDA_XML_PATH.exists():
            self.model = build_studio_panda_model(task)
        else:
            xml_str = _build_scene_xml(task)
            self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)

        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pusher_site")
        self.obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
        self.goal_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_marker")
        self.obj_jnt_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
        ]
        self.obj_jnt_qvel_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
        ]

        self.blocker_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blocker_obj")
        self.blocker_qpos_adr = (
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blocker_free")]
            if self.blocker_body_id >= 0
            else -1
        )
        self.obstacle_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_body")

        # Workspace limits for EE pusher tip (slide_shoot restricts x <= 0.53!)
        if task == "slide_shoot":
            self.ws_low = np.array([0.28, -0.26, 0.020], dtype=np.float64)
            self.ws_high = np.array([0.53, 0.26, 0.068], dtype=np.float64)
            self.delta_scale = np.array([0.055, 0.055, 0.018], dtype=np.float64)
        else:
            self.ws_low = np.array([0.26, -0.27, 0.022], dtype=np.float64)
            self.ws_high = np.array([0.74, 0.27, 0.072], dtype=np.float64)
            self.delta_scale = np.array([0.042, 0.042, 0.018], dtype=np.float64)

        self.substeps = 25  # 25 * 0.002s = 0.05s = 20 Hz control
        self.desired_ee = np.array([0.40, 0.0, 0.05], dtype=np.float64)
        self.goal_pos = np.array([0.52, 0.0], dtype=np.float64)
        self.goal_yaw = 0.0
        self.step_count = 0
        self._prev_ee = np.zeros(3, dtype=np.float64)

        self._obs_renderer: mujoco.Renderer | None = None
        self._hd_renderer: mujoco.Renderer | None = None

    def _get_obs_renderer(self) -> mujoco.Renderer:
        if self._obs_renderer is None:
            self._obs_renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        return self._obs_renderer

    def render_rgb(self, width: int = 320, height: int = 240, camera: str | None = None) -> np.ndarray:
        """Render high-res RGB frame [H, W, 3] uint8 for UI / video recording."""
        if self._hd_renderer is None or self._hd_renderer.width != width or self._hd_renderer.height != height:
            if self._hd_renderer is not None:
                self._hd_renderer.close()
            self._hd_renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._hd_renderer.update_scene(self.data, camera=camera or self.camera_name)
        return self._hd_renderer.render()

    def _dls_ik_step(self, target_pos: np.ndarray) -> np.ndarray:
        """Compute 7-DoF Franka Panda joint target using Damped Least Squares IK + nullspace."""
        ee_pos = self.data.site_xpos[self.site_id].copy()
        ee_mat = self.data.site_xmat[self.site_id].reshape(3, 3)
        # Desired orientation: pusher pointing straight down (-z)
        des_mat = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

        err_pos = target_pos - ee_pos
        err_rot = 0.5 * (
            np.cross(ee_mat[:, 0], des_mat[:, 0])
            + np.cross(ee_mat[:, 1], des_mat[:, 1])
            + np.cross(ee_mat[:, 2], des_mat[:, 2])
        )
        err = np.concatenate([3.5 * err_pos, 1.5 * err_rot])

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])  # [6, 7]

        lam = 0.08
        JJt = J @ J.T + (lam ** 2) * np.eye(6)
        J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))

        q_cur = self.data.qpos[:7].copy()
        null_proj = np.eye(7) - J_pinv @ J
        dq = J_pinv @ err + null_proj @ (0.25 * (PANDA_HOME_QPOS - q_cur))
        dq = np.clip(dq, -0.35, 0.35)

        q_target = q_cur + dq
        q_low = self.model.jnt_range[:7, 0]
        q_high = self.model.jnt_range[:7, 1]
        return np.clip(q_target, q_low, q_high)

    def set_goal(
        self,
        gx: float,
        gy: float,
        gyaw: float | None = None,
        refresh_obs: bool = False,
    ) -> dict[str, np.ndarray] | None:
        """Atomically update goal pose, reset progress-reward baseline, and optionally refresh obs.

        If the goal has not actually changed (within 1e-6), preserves existing frame_stack
        history and returns None when refresh_obs=True so repeated UI stepping does not
        wipe multi-frame velocity context.
        """
        new_pos = np.array([gx, gy], dtype=np.float64)
        pos_changed = not np.allclose(self.goal_pos, new_pos, atol=1e-6)
        yaw_changed = (gyaw is not None) and (abs(self.goal_yaw - float(gyaw)) > 1e-6)
        if not pos_changed and not yaw_changed:
            return None

        self.goal_pos = new_pos
        if gyaw is not None:
            self.goal_yaw = float(gyaw)
        self.model.body_pos[self.goal_body_id, :2] = self.goal_pos
        self.model.body_quat[self.goal_body_id] = _yaw_to_quat(self.goal_yaw)
        mujoco.mj_forward(self.model, self.data)
        # Reset progress-shaping baseline so moving the goal never injects spurious reward!
        self._prev_dist_obj_goal = float(np.linalg.norm(self.data.xpos[self.obj_body_id, :2] - self.goal_pos))
        self._prev_yaw_err = abs(_angle_diff(_quat_to_yaw(self.data.xquat[self.obj_body_id]), self.goal_yaw))
        if refresh_obs:
            # Clear stale stacked frames only when goal actually changed
            self._frame_buf = []
            return self._get_obs()
        return None

    def apply_disturbance(self, impulse_xy: tuple[float, float] | None = None) -> None:
        """Apply a physical impulse to the target object (for live robustness testing)."""
        if impulse_xy is None:
            angle = float(self.rng.uniform(0, 2 * math.pi))
            mag = float(self.rng.uniform(0.35, 0.65))
            impulse_xy = (mag * math.cos(angle), mag * math.sin(angle))
        v_adr = self.obj_jnt_qvel_adr
        self.data.qvel[v_adr] += impulse_xy[0]
        self.data.qvel[v_adr + 1] += impulse_xy[1]
        self.data.qvel[v_adr + 5] += float(self.rng.uniform(-1.5, 1.5))

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = PANDA_HOME_QPOS + self.rng.uniform(-0.04, 0.04, size=7)
        self.data.ctrl[:7] = self.data.qpos[:7].copy()
        if self.model.nu >= 8:
            self.data.ctrl[7] = 0.0  # Keep official Panda fingers neatly closed around pusher

        # Randomize task object & goal configurations
        if self.task == "push_t":
            gx = float(self.rng.uniform(0.48, 0.58))
            gy = float(self.rng.uniform(-0.06, 0.06))
            gyaw = float(self.rng.uniform(-0.5, 0.5))
            self.set_goal(gx, gy, gyaw)

            ox = float(self.rng.uniform(0.36, 0.46))
            oy = float(self.rng.uniform(-0.14, 0.14))
            oyaw = float(self.rng.uniform(-1.2, 1.2))
            self.data.qpos[self.obj_jnt_qpos_adr : self.obj_jnt_qpos_adr + 3] = [ox, oy, 0.023]
            self.data.qpos[self.obj_jnt_qpos_adr + 3 : self.obj_jnt_qpos_adr + 7] = _yaw_to_quat(oyaw)

        elif self.task == "obstacle_push":
            obs_x = float(self.rng.uniform(0.47, 0.53))
            obs_y = float(self.rng.uniform(-0.03, 0.03))
            self.model.body_pos[self.obstacle_body_id, :2] = [obs_x, obs_y]

            side = 1.0 if self.rng.random() > 0.5 else -1.0
            gx = float(self.rng.uniform(0.46, 0.58))
            gy = side * float(self.rng.uniform(0.13, 0.19))
            self.set_goal(gx, gy, 0.0)

            ox = float(self.rng.uniform(0.42, 0.52))
            oy = -side * float(self.rng.uniform(0.12, 0.18))
            self.data.qpos[self.obj_jnt_qpos_adr : self.obj_jnt_qpos_adr + 3] = [ox, oy, 0.025]
            self.data.qpos[self.obj_jnt_qpos_adr + 3 : self.obj_jnt_qpos_adr + 7] = [1, 0, 0, 0]

        elif self.task == "slide_shoot":
            gx = float(self.rng.uniform(0.67, 0.76))
            gy = float(self.rng.uniform(-0.14, 0.14))
            self.set_goal(gx, gy, 0.0)

            ox = float(self.rng.uniform(0.36, 0.45))
            oy = float(self.rng.uniform(-0.12, 0.12))
            self.data.qpos[self.obj_jnt_qpos_adr : self.obj_jnt_qpos_adr + 3] = [ox, oy, 0.019]
            self.data.qpos[self.obj_jnt_qpos_adr + 3 : self.obj_jnt_qpos_adr + 7] = [1, 0, 0, 0]

        elif self.task == "clear_push":
            gx = float(self.rng.uniform(0.52, 0.60))
            gy = float(self.rng.uniform(0.06, 0.14))
            self.set_goal(gx, gy, 0.0)

            ox = float(self.rng.uniform(0.38, 0.46))
            oy = float(self.rng.uniform(-0.15, -0.05))
            self.data.qpos[self.obj_jnt_qpos_adr : self.obj_jnt_qpos_adr + 3] = [ox, oy, 0.025]
            self.data.qpos[self.obj_jnt_qpos_adr + 3 : self.obj_jnt_qpos_adr + 7] = [1, 0, 0, 0]

            # Blocker starts right near the goal/path
            bx = gx - float(self.rng.uniform(0.0, 0.04))
            by = gy - float(self.rng.uniform(0.0, 0.04))
            self.data.qpos[self.blocker_qpos_adr : self.blocker_qpos_adr + 3] = [bx, by, 0.029]
            self.data.qpos[self.blocker_qpos_adr + 3 : self.blocker_qpos_adr + 7] = [1, 0, 0, 0]

        mujoco.mj_forward(self.model, self.data)
        # Settle arm cleanly near start position right at pushing height
        self.desired_ee = np.array([0.36, 0.0, 0.028], dtype=np.float64)
        for _ in range(30):
            self.data.ctrl[:7] = self._dls_ik_step(self.desired_ee)
            mujoco.mj_step(self.model, self.data)

        # Re-zero object velocity after initial settle
        self.data.qvel[self.obj_jnt_qvel_adr : self.obj_jnt_qvel_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._prev_ee = self.data.site_xpos[self.site_id].copy()
        self._prev_dist_obj_goal = float(np.linalg.norm(self.data.xpos[self.obj_body_id, :2] - self.goal_pos))
        self._prev_yaw_err = abs(_angle_diff(_quat_to_yaw(self.data.xquat[self.obj_body_id]), self.goal_yaw))
        self.step_count = 0
        self._frame_buf = []
        return self._get_obs()

    def _get_obs(self) -> dict[str, np.ndarray]:
        ee_pos = self.data.site_xpos[self.site_id].copy()
        ee_vel = (ee_pos - self._prev_ee) / (self.substeps * self.model.opt.timestep)

        obj_pos = self.data.xpos[self.obj_body_id].copy()
        obj_quat = self.data.xquat[self.obj_body_id].copy()
        obj_yaw = _quat_to_yaw(obj_quat)
        obj_vel = self.data.qvel[self.obj_jnt_qvel_adr : self.obj_jnt_qvel_adr + 3].copy()

        aux_xy = np.zeros(2, dtype=np.float64)
        if self.obstacle_body_id >= 0:
            aux_xy = self.model.body_pos[self.obstacle_body_id, :2].copy()
        elif self.blocker_body_id >= 0:
            aux_xy = self.data.xpos[self.blocker_body_id, :2].copy()

        rel_obj_goal = obj_pos[:2] - self.goal_pos
        rel_ee_obj = ee_pos[:2] - obj_pos[:2]

        state = np.array(
            [
                ee_pos[0], ee_pos[1], ee_pos[2],
                ee_vel[0], ee_vel[1], ee_vel[2],
                obj_pos[0], obj_pos[1], obj_pos[2],
                math.cos(obj_yaw), math.sin(obj_yaw),
                obj_vel[0], obj_vel[1], obj_vel[2],
                self.goal_pos[0], self.goal_pos[1],
                math.cos(self.goal_yaw), math.sin(self.goal_yaw),
                rel_obj_goal[0], rel_obj_goal[1],
                rel_ee_obj[0], rel_ee_obj[1],
                aux_xy[0], aux_xy[1],
            ],
            dtype=np.float32,
        )

        proprio = np.array(
            [
                ee_pos[0], ee_pos[1], ee_pos[2],
                ee_vel[0], ee_vel[1], ee_vel[2],
                self.goal_pos[0], self.goal_pos[1],
                math.cos(self.goal_yaw), math.sin(self.goal_yaw),
            ],
            dtype=np.float32,
        )

        pose = np.array(
            [
                obj_pos[0], obj_pos[1],
                math.cos(obj_yaw), math.sin(obj_yaw),
                ee_pos[0], ee_pos[1], ee_pos[2],
            ],
            dtype=np.float32,
        )

        obs: dict[str, np.ndarray] = {
            "state": state,
            "proprio": proprio,
            "pose": pose,
        }
        if self.render_obs:
            renderer = self._get_obs_renderer()
            renderer.update_scene(self.data, camera=self.camera_name)
            rgb = renderer.render()  # [H, W, 3] uint8
            chw = np.transpose(rgb, (2, 0, 1)).copy()  # [3, 64, 64] uint8
            if self.frame_stack == 1:
                obs["image"] = chw
            else:
                if not self._frame_buf:
                    self._frame_buf = [chw] * self.frame_stack
                else:
                    self._frame_buf.pop(0)
                    self._frame_buf.append(chw)
                obs["image"] = np.concatenate(self._frame_buf, axis=0)  # [3*K, 64, 64] uint8
        return obs

    def _compute_reward_and_info(self) -> tuple[float, dict[str, Any]]:
        ee_pos = self.data.site_xpos[self.site_id]
        obj_pos = self.data.xpos[self.obj_body_id]
        obj_yaw = _quat_to_yaw(self.data.xquat[self.obj_body_id])

        dist_ee_obj = float(np.linalg.norm(ee_pos - np.array([obj_pos[0], obj_pos[1], 0.028])))
        dist_obj_goal = float(np.linalg.norm(obj_pos[:2] - self.goal_pos))
        yaw_err = abs(_angle_diff(obj_yaw, self.goal_yaw))

        # Potential-based progress shaping (strong signal for pushing object toward goal)
        prev_d = getattr(self, "_prev_dist_obj_goal", dist_obj_goal)
        r_prog = 20.0 * (prev_d - dist_obj_goal)
        self._prev_dist_obj_goal = dist_obj_goal

        prev_y = getattr(self, "_prev_yaw_err", yaw_err)
        r_yaw_prog = 6.0 * (prev_y - yaw_err)
        self._prev_yaw_err = yaw_err

        # Approach shaping encourages touching the object early without dominating goal reward
        r_reach = 0.20 * math.exp(-7.0 * dist_ee_obj)
        r_pos = 1.80 * math.exp(-6.5 * dist_obj_goal)

        if self.task == "push_t":
            # Orientation progress + dense alignment reward
            r_yaw = 1.05 * math.exp(-2.5 * yaw_err) * (0.35 + 0.65 * math.exp(-4.0 * dist_obj_goal))
            success = (dist_obj_goal < 0.048) and (yaw_err < 0.32)
            reward = r_reach + r_pos + r_yaw + r_prog + r_yaw_prog + (4.0 if success else 0.0)
        elif self.task == "obstacle_push":
            obs_xy = self.model.body_pos[self.obstacle_body_id, :2]
            dist_obs = float(np.linalg.norm(obj_pos[:2] - obs_xy))
            r_clear = -0.35 * max(0.0, 0.085 - dist_obs) * 10.0
            success = dist_obj_goal < 0.052
            reward = r_reach + 1.5 * r_pos + r_prog + r_clear + (4.0 if success else 0.0)
        elif self.task == "slide_shoot":
            # Reward sliding puck toward distant goal outside reach
            success = dist_obj_goal < 0.065
            reward = r_reach + 2.0 * math.exp(-4.5 * dist_obj_goal) + r_prog + (4.5 if success else 0.0)
        elif self.task == "clear_push":
            blocker_xy = self.data.xpos[self.blocker_body_id, :2]
            dist_blocker_goal = float(np.linalg.norm(blocker_xy - self.goal_pos))
            r_clear = 0.45 * min(dist_blocker_goal / 0.14, 1.0)
            success = (dist_obj_goal < 0.052) and (dist_blocker_goal > 0.075)
            reward = r_reach + 1.4 * r_pos + r_prog + r_clear + (4.0 if success else 0.0)
        else:
            success = dist_obj_goal < 0.05
            reward = r_reach + r_pos + r_prog

        info = {
            "dist_obj_goal": dist_obj_goal,
            "yaw_err": yaw_err,
            "success": float(success),
            "obj_xy": obj_pos[:2].copy(),
            "goal_xy": self.goal_pos.copy(),
            "ee_xyz": ee_pos.copy(),
        }
        return float(reward), info

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._prev_ee = self.data.site_xpos[self.site_id].copy()

        self.desired_ee = np.clip(
            self.desired_ee + self.delta_scale * action,
            self.ws_low,
            self.ws_high,
        )

        for _ in range(self.substeps):
            self.data.ctrl[:7] = self._dls_ik_step(self.desired_ee)
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self._get_obs()
        reward, info = self._compute_reward_and_info()
        done = self.step_count >= self.max_steps
        return obs, reward, done, info

    def close(self) -> None:
        if self._obs_renderer is not None:
            self._obs_renderer.close()
            self._obs_renderer = None
        if self._hd_renderer is not None:
            self._hd_renderer.close()
            self._hd_renderer = None
