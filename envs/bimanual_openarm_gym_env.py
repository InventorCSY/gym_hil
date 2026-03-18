"""Base environment for bimanual openarm robots with end-effector Cartesian control."""

from pathlib import Path
from typing import Literal
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from gym_hil.controllers import opspace
from gym_hil.controllers.opspace import mat_to_quat
from gym_hil.mujoco_gym_env import (
    GymRenderingSpec,
    MujocoGymEnv,
    GRIPPER_RANGE_MAX,
    GRIPPER_SPEED_FACTOR,
)

class BimanualOpenArmGymEnv(MujocoGymEnv):
    """Base class for OpenArm robot environments."""

    def __init__(
        self,
        xml_path: Path | None = None,
        seed: int = 0,
        control_dt: float = 0.02,
        physics_dt: float = 0.002,
        render_spec: GymRenderingSpec = GymRenderingSpec(),  # noqa: B008
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        image_obs: bool = False,
        # Left arm
        left_home_position: np.ndarray = np.asarray([np.pi/4 , 0, 0, np.pi/2, 0.0, 0.0, -np.pi/4]),  # noqa: B008
        left_cartesian_bounds: np.ndarray = np.asarray([[0.1, -0.2, 0.0], [0.4, 0.2, 0.4]]),  # noqa: B008
        # Right arm
        right_home_position: np.ndarray = np.asarray([-np.pi/4, 0.0, 0.0, np.pi/2, 0.0, 0.0, np.pi/4]),  # noqa: B008
        right_cartesian_bounds: np.ndarray = np.asarray([[0.1, -0.6, 0.0], [0.4, 0.0, 0.4]]),  # noqa: B008
    ):
        if xml_path is None:
            # Default to a placeholder path if not provided
            xml_path = Path(__file__).parent.parent / "gym_hil" / "assets" / "openarm_scene.xml"

        super().__init__(
            xml_path=xml_path,
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            render_spec=render_spec,
        )

        self._left_home_position = left_home_position
        self._left_cartesian_bounds = left_cartesian_bounds
        self._right_home_position = right_home_position
        self._right_cartesian_bounds = right_cartesian_bounds

        self.metadata = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": int(np.round(1.0 / self.control_dt)),
        }

        self.render_mode = render_mode
        self.image_obs = image_obs

        # Setup cameras
        camera_name_1 = "front"
        camera_name_2 = "left_wrist_cam_rgb"
        camera_name_3 = "right_wrist_cam_rgb"
        camera_id_1 = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name_1)
        camera_id_2 = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name_2)
        camera_id_3 = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name_3)
        self.camera_id = (camera_id_1, camera_id_2, camera_id_3)

        # Cache robot IDs (Left)
        left_joint_names = [f"openarm_left_joint{i}" for i in range(1, 8)]
        left_actuator_names = [f"left_joint{i}_ctrl" for i in range(1, 8)]

        self._left_robot_dof_ids = np.asarray([self._model.joint(name).id for name in left_joint_names])
        self._left_robot_ctrl_ids = np.asarray([self._model.actuator(name).id for name in left_actuator_names])
        self._left_gripper_ctrl_ids = np.array([
            self._model.actuator("left_finger1_ctrl").id,
            self._model.actuator("left_finger2_ctrl").id,
        ])
        self._left_pinch_site_id = self._model.site("left_pinch").id

        # Cache robot IDs (Right)
        right_joint_names = [f"openarm_right_joint{i}" for i in range(1, 8)]
        right_actuator_names = [f"right_joint{i}_ctrl" for i in range(1, 8)]

        self._right_robot_dof_ids = np.asarray([self._model.joint(name).id for name in right_joint_names])
        self._right_robot_ctrl_ids = np.asarray([self._model.actuator(name).id for name in right_actuator_names])
        self._right_gripper_ctrl_ids = np.array([
            self._model.actuator("right_finger1_ctrl").id,
            self._model.actuator("right_finger2_ctrl").id,
        ])
        self._right_pinch_site_id = self._model.site("right_pinch").id

        # Initial TCP orientations, populated in reset_robot()
        self._left_init_quat: np.ndarray | None = None
        self._right_init_quat: np.ndarray | None = None

        # Setup observation and action spaces
        self._setup_observation_space()
        self._setup_action_space()

        # Initialize renderer
        self._viewer = mujoco.Renderer(self.model, height=render_spec.height, width=render_spec.width)
        self._viewer.render()

    def _setup_observation_space(self):
        base_obs_space = {
            "agent_pos_left": spaces.Dict(
                {
                    "tcp_pose": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
                    "tcp_vel": spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
                    "gripper_pose": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
                }
            ),
            "agent_pos_right": spaces.Dict(
                {
                    "tcp_pose": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
                    "tcp_vel": spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
                    "gripper_pose": spaces.Box(-1, 1, shape=(1,), dtype=np.float32),
                }
            )
        }
        self.observation_space = spaces.Dict(base_obs_space)

        if self.image_obs:
            self.observation_space = spaces.Dict(
                {
                    **base_obs_space,
                    "pixels": spaces.Dict(
                        {
                            "front": spaces.Box(0, 255, (self._render_specs.height, self._render_specs.width, 3), dtype=np.uint8),
                            "left_wrist": spaces.Box(0, 255, (self._render_specs.height, self._render_specs.width, 3), dtype=np.uint8),
                            "right_wrist": spaces.Box(0, 255, (self._render_specs.height, self._render_specs.width, 3), dtype=np.uint8),
                        }
                    ),
                }
            )


    def _setup_action_space(self):
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(14,), dtype=np.float32)

    def reset_robot(self):
        self._data.qpos[self._left_robot_dof_ids] = self._left_home_position
        self._data.ctrl[self._left_robot_ctrl_ids] = 0.0
        self._data.qvel[self._left_robot_dof_ids] = 0.0

        self._data.qpos[self._right_robot_dof_ids] = self._right_home_position
        self._data.ctrl[self._right_robot_ctrl_ids] = 0.0
        self._data.qvel[self._right_robot_dof_ids] = 0.0

        mujoco.mj_forward(self._model, self._data)

        # Cache initial TCP orientations (computed once per reset, zero per-step cost)
        self._left_init_quat = mat_to_quat(
            self._data.site_xmat[self._left_pinch_site_id].reshape(3, 3)
        ).copy()
        self._right_init_quat = mat_to_quat(
            self._data.site_xmat[self._right_pinch_site_id].reshape(3, 3)
        ).copy()

        if self._left_pinch_site_id != -1 and self._model.nmocap > 0:
            tcp_pos = self._data.sensor("left_pinch_pos").data
            tcp_quat = self._data.sensor("left_pinch_quat").data    
            self._data.mocap_pos[0] = tcp_pos
            self._data.mocap_quat[0] = tcp_quat

        if self._right_pinch_site_id != -1 and self._model.nmocap > 1:
            tcp_pos = self._data.sensor("right_pinch_pos").data
            tcp_quat = self._data.sensor("right_pinch_quat").data
            self._data.mocap_pos[1] = tcp_pos
            self._data.mocap_quat[1] = tcp_quat

    def apply_action(self, action):
        """Apply the action to the robot using OSC."""
        action_left = action[:7]
        action_right = action[7:] if len(action) >= 14 else None
        self._update_targets(action_left, is_right=False)
        if action_right is not None:
            self._update_targets(action_right, is_right=True)

        # Apply operational space control
        for _ in range(self._n_substeps):
            tau_left = self._compute_tau(is_right=False)
            self._data.ctrl[self._left_robot_ctrl_ids] = tau_left

            tau_right = self._compute_tau(is_right=True)
            self._data.ctrl[self._right_robot_ctrl_ids] = tau_right

            mujoco.mj_step(self._model, self._data)

    def _update_targets(self, action, is_right=False):
        x, y, z, rx, ry, rz, grasp_command = action
        mocap_id = 1 if is_right else 0
        bounds = self._right_cartesian_bounds if is_right else self._left_cartesian_bounds
        gripper_ids = self._right_gripper_ctrl_ids if is_right else self._left_gripper_ctrl_ids

        # Set the mocap position
        if self._model.nmocap > mocap_id:
            pos = self._data.mocap_pos[mocap_id].copy()
            dpos = np.asarray([x, y, z])
            npos = np.clip(pos + dpos, *bounds)
            self._data.mocap_pos[mocap_id] = npos

            # Every step, forcibly reset orientation target to initial TCP orientation,
            # preventing any accumulated drift in the orientation reference.
            init_quat = self._right_init_quat if is_right else self._left_init_quat
            if init_quat is not None:
                self._data.mocap_quat[mocap_id] = init_quat

        # Set gripper grasp (openarm uses ctrlrange 0-0.044m, scale accordingly)
        # Both finger1 and finger2 must be set to the same value for symmetric opening.
        # Previously only finger1 was set, so finger2 stayed at 0 and the equality
        # constraint caused the gripper to not open fully.
        if len(gripper_ids) > 0:
            OPENARM_GRIPPER_CTRL_RANGE = 0.044  # MuJoCo actuator ctrlrange
            g = self._data.ctrl[gripper_ids[0]] / OPENARM_GRIPPER_CTRL_RANGE
            ng = np.clip(g + grasp_command * GRIPPER_SPEED_FACTOR, 0.0, GRIPPER_RANGE_MAX)
            ctrl_val = ng * OPENARM_GRIPPER_CTRL_RANGE
            for gid in gripper_ids:
                self._data.ctrl[gid] = ctrl_val

    def _compute_tau(self, is_right=False):
        pinch_site_id = self._right_pinch_site_id if is_right else self._left_pinch_site_id
        dof_ids = self._right_robot_dof_ids if is_right else self._left_robot_dof_ids
        mocap_id = 1 if is_right else 0
        home_pos = self._right_home_position if is_right else self._left_home_position

        if self._model.nmocap <= mocap_id:
            return np.zeros(len(dof_ids))

        # Read orientation target from mocap_quat (kept in sync with _init_quat every step
        # by _update_targets) so that mocap is the single source of truth for both
        # position and orientation targets.
        # ori_quat = self._data.mocap_quat[mocap_id]
        ori_quat = self._right_init_quat if is_right else self._left_init_quat
        return opspace(
            model=self._model,
            data=self._data,
            site_id=pinch_site_id,
            dof_ids=dof_ids,
            pos=self._data.mocap_pos[mocap_id],
            ori=ori_quat,
            joint=home_pos,
            pos_gains=(400.0, 400.0, 400.0),
            ori_gains=(400.0, 400.0, 400.0),
            nullspace_stiffness=20.0,
            gravity_comp=True,
        )

    def get_robot_state(self):
        state_left = self._get_robot_state_single(is_right=False)
        state_right = self._get_robot_state_single(is_right=True)
        return np.concatenate([state_left, state_right])

    def _get_robot_state_single(self, is_right=False):
        if is_right:
            tcp_pos = self._data.sensor("right_pinch_pos").data
            tcp_quat = self._data.sensor("right_pinch_quat").data
        else:
            tcp_pos = self._data.sensor("left_pinch_pos").data
            tcp_quat = self._data.sensor("left_pinch_quat").data

        dof_ids = self._right_robot_dof_ids if is_right else self._left_robot_dof_ids
        qpos = self.data.qpos[dof_ids].astype(np.float32)
        qvel = self.data.qvel[dof_ids].astype(np.float32)
        gripper_pose = self.get_gripper_pose(is_right=is_right)

        return np.concatenate([qpos, qvel, gripper_pose, tcp_pos])

    def render(self):
        """Render the environment and return frames from all cameras."""
        rendered_frames = []
        for cam_id in self.camera_id:
            self._viewer.update_scene(self.data, camera=cam_id)
            rendered_frames.append(self._viewer.render())
        return rendered_frames

    def get_gripper_pose(self, is_right=False):
        gripper_ids = self._right_gripper_ctrl_ids if is_right else self._left_gripper_ctrl_ids
        if len(gripper_ids) > 0:
            return np.array([self._data.ctrl[gripper_ids[0]]], dtype=np.float32)
        return np.array([0.0], dtype=np.float32)
