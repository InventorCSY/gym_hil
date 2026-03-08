#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from gym_hil.controllers import opspace

MAX_GRIPPER_COMMAND = 255


@dataclass(frozen=True)
class GymRenderingSpec:
    height: int = 128
    width: int = 128
    camera_id: str | int = -1
    mode: Literal["rgb_array", "human"] = "rgb_array"


class MujocoGymEnv(gym.Env):
    """MujocoEnv with gym interface."""

    def __init__(
        self,
        xml_path: Path,
        seed: int = 0,
        control_dt: float = 0.02,
        physics_dt: float = 0.002,
        render_spec: GymRenderingSpec = GymRenderingSpec(),  # noqa: B008
    ):
        self._model = mujoco.MjModel.from_xml_path(xml_path.as_posix())
        self._model.vis.global_.offwidth = render_spec.width
        self._model.vis.global_.offheight = render_spec.height
        self._data = mujoco.MjData(self._model)
        self._model.opt.timestep = physics_dt
        self._control_dt = control_dt
        self._n_substeps = int(control_dt // physics_dt)
        self._random = np.random.RandomState(seed)
        self._viewer: Optional[mujoco.Renderer] = None
        self._render_specs = render_spec

    def render(self):
        if self._viewer is None:
            self._viewer = mujoco.Renderer(
                model=self._model,
                height=self._render_specs.height,
                width=self._render_specs.width,
            )
        self._viewer.update_scene(self._data, camera=self._render_specs.camera_id)
        return self._viewer.render()

    def close(self) -> None:
        """Release graphics resources if they exist.

        In MuJoCo < 2.3.0 `mujoco.Renderer` had no `close()` member.  Calling
        it unconditionally therefore raises `AttributeError`.  We check for
        the attribute first and fall back to a no-op, keeping compatibility
        across MuJoCo versions.
        """

        viewer = self._viewer
        if viewer is None:
            return

        if hasattr(viewer, "close") and callable(viewer.close):
            try:  # noqa: SIM105
                viewer.close()
            except Exception:
                # Ignore errors coming from already freed OpenGL contexts or
                # older MuJoCo builds.
                pass

        self._viewer = None

    # Accessors.

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    @property
    def control_dt(self) -> float:
        return self._control_dt

    @property
    def physics_dt(self) -> float:
        return self._model.opt.timestep

    @property
    def random_state(self) -> np.random.RandomState:
        return self._random


class FrankaGymEnv(MujocoGymEnv):
    """Base class for Franka Panda robot environments."""

    def __init__(
        self,
        xml_path: Path | None = None,
        seed: int = 0,
        control_dt: float = 0.02,
        physics_dt: float = 0.002,
        render_spec: GymRenderingSpec = GymRenderingSpec(),  # noqa: B008
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        image_obs: bool = False,
        home_position: np.ndarray = np.asarray((0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4)),  # noqa: B008
        cartesian_bounds: np.ndarray = np.asarray([[0.2, -0.3, 0], [0.6, 0.3, 0.5]]),  # noqa: B008
    ):
        if xml_path is None:
            xml_path = Path(__file__).parent.parent / "gym_hil" / "assets" / "scene.xml"

        super().__init__(
            xml_path=xml_path,
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            render_spec=render_spec,
        )

        self._home_position = home_position
        self._cartesian_bounds = cartesian_bounds

        self.metadata = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": int(np.round(1.0 / self.control_dt)),
        }

        self.render_mode = render_mode
        self.image_obs = image_obs

        # Setup cameras
        camera_name_1 = "front"
        camera_name_2 = "handcam_rgb"
        camera_id_1 = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name_1)
        camera_id_2 = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name_2)
        self.camera_id = (camera_id_1, camera_id_2)

        # Cache robot IDs
        self._panda_dof_ids = np.asarray([self._model.joint(f"joint{i}").id for i in range(1, 8)])
        self._panda_ctrl_ids = np.asarray([self._model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self._gripper_ctrl_id = self._model.actuator("fingers_actuator").id
        self._pinch_site_id = self._model.site("pinch").id

        # Setup observation and action spaces
        self._setup_observation_space()
        self._setup_action_space()

        # Initialize renderer
        self._viewer = mujoco.Renderer(self.model, height=render_spec.height, width=render_spec.width)
        self._viewer.render()

    def _setup_observation_space(self):
        """Setup the observation space for the Franka environment."""
        base_obs_space = {
            "agent_pos": spaces.Dict(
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
                            "front": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self._render_specs.height, self._render_specs.width, 3),
                                dtype=np.uint8,
                            ),
                            "wrist": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self._render_specs.height, self._render_specs.width, 3),
                                dtype=np.uint8,
                            ),
                        }
                    ),
                }
            )

    def _setup_action_space(self):
        """Setup the action space for the Franka environment."""
        self.action_space = spaces.Box(
            low=np.asarray([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset_robot(self):
        """Reset the robot to home position."""
        self._data.qpos[self._panda_dof_ids] = self._home_position
        self._data.ctrl[self._panda_ctrl_ids] = 0.0
        mujoco.mj_forward(self._model, self._data)

        # Reset mocap body to home position
        tcp_pos = self._data.sensor("2f85/pinch_pos").data
        self._data.mocap_pos[0] = tcp_pos

    def apply_action(self, action):
        """Apply the action to the robot."""
        x, y, z, rx, ry, rz, grasp_command = action

        # Set the mocap position
        pos = self._data.mocap_pos[0].copy()
        dpos = np.asarray([x, y, z])
        npos = np.clip(pos + dpos, *self._cartesian_bounds)
        self._data.mocap_pos[0] = npos

        # Set gripper grasp
        g = self._data.ctrl[self._gripper_ctrl_id] / MAX_GRIPPER_COMMAND
        ng = np.clip(g + grasp_command, 0.0, 1.0)
        self._data.ctrl[self._gripper_ctrl_id] = ng * MAX_GRIPPER_COMMAND

        # Apply operational space control
        for _ in range(self._n_substeps):
            tau = opspace(
                model=self._model,
                data=self._data,
                site_id=self._pinch_site_id,
                dof_ids=self._panda_dof_ids,
                pos=self._data.mocap_pos[0],
                ori=self._data.mocap_quat[0],
                joint=self._home_position,
                gravity_comp=True,
            )
            self._data.ctrl[self._panda_ctrl_ids] = tau
            mujoco.mj_step(self._model, self._data)

    def get_robot_state(self):
        """Get the current state of the robot."""
        tcp_pos = self._data.sensor("2f85/pinch_pos").data
        # tcp_quat = self._data.sensor("2f85/pinch_quat").data
        # tcp_vel = self._data.sensor("2f85/pinch_vel").data
        # tcp_angvel = self._data.sensor("2f85/pinch_angvel").data
        qpos = self.data.qpos[self._panda_dof_ids].astype(np.float32)
        qvel = self.data.qvel[self._panda_dof_ids].astype(np.float32)
        gripper_pose = self.get_gripper_pose()

        return np.concatenate([qpos, qvel, gripper_pose, tcp_pos])

    def render(self):
        """Render the environment and return frames from multiple cameras."""
        rendered_frames = []
        for cam_id in self.camera_id:
            self._viewer.update_scene(self.data, camera=cam_id)
            rendered_frames.append(self._viewer.render())
        return rendered_frames

    def get_gripper_pose(self):
        """Get the current pose of the gripper."""
        return np.array([self._data.ctrl[self._gripper_ctrl_id]], dtype=np.float32)


class OpenArmGymEnv(MujocoGymEnv):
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
        left_home_position: np.ndarray = np.asarray([0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0]),  # noqa: B008
        left_cartesian_bounds: np.ndarray = np.asarray([[0.1, -0.2, 0.0], [0.4, 0.2, 0.4]]),  # noqa: B008
        left_joint_names: list[str] | None = None,
        left_actuator_names: list[str] | None = None,
        left_gripper_actuator_name: str = "left_finger1_ctrl",
        left_pinch_site_name: str = "left_pinch",
        # Right arm
        right_joint_names: list[str] | None = None,
        right_actuator_names: list[str] | None = None,
        right_gripper_actuator_name: str = "right_finger1_ctrl",
        right_pinch_site_name: str = "right_pinch",
        right_home_position: np.ndarray = np.asarray([0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0]),  # noqa: B008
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
        self.camera_id = []
        for cam_name in ["front", "handcam_rgb"]:
            cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            if cam_id != -1:
                self.camera_id.append(cam_id)
        if not self.camera_id:
            self.camera_id = [-1]

        # Cache robot IDs (Left)
        if left_joint_names is None:
            left_joint_names = [f"openarm_left_joint{i}" for i in range(1, 8)]
        if left_actuator_names is None:
            left_actuator_names = [f"left_joint{i}_ctrl" for i in range(1, 8)]

        self._left_robot_dof_ids = np.asarray([self._model.joint(name).id for name in left_joint_names])
        self._left_robot_ctrl_ids = np.asarray([self._model.actuator(name).id for name in left_actuator_names])
        
        self._left_gripper_ctrl_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, left_gripper_actuator_name)
        self._left_pinch_site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, left_pinch_site_name)

        # Cache robot IDs (Right)
        if right_joint_names is None:
            right_joint_names = [f"openarm_right_joint{i}" for i in range(1, 8)]
        if right_actuator_names is None:
            right_actuator_names = [f"right_joint{i}_ctrl" for i in range(1, 8)]

        self._right_robot_dof_ids = np.asarray([self._model.joint(name).id for name in right_joint_names])
        self._right_robot_ctrl_ids = np.asarray([self._model.actuator(name).id for name in right_actuator_names])
        self._right_gripper_ctrl_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, right_gripper_actuator_name)
        self._right_pinch_site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, right_pinch_site_name)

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

        if self._left_pinch_site_id != -1 and self._model.nmocap > 0:
            tcp_pos = self._data.site(self._left_pinch_site_id).xpos
            self._data.mocap_pos[0] = tcp_pos
            mujoco.mju_mat2Quat(self._data.mocap_quat[0], self._data.site(self._left_pinch_site_id).xmat)

        if self._right_pinch_site_id != -1 and self._model.nmocap > 1:
            tcp_pos = self._data.site(self._right_pinch_site_id).xpos
            self._data.mocap_pos[1] = tcp_pos
            mujoco.mju_mat2Quat(self._data.mocap_quat[1], self._data.site(self._right_pinch_site_id).xmat)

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
        gripper_id = self._right_gripper_ctrl_id if is_right else self._left_gripper_ctrl_id

        # Set the mocap position
        if self._model.nmocap > mocap_id:
            pos = self._data.mocap_pos[mocap_id].copy()
            dpos = np.asarray([x, y, z])
            npos = np.clip(pos + dpos, *bounds)
            self._data.mocap_pos[mocap_id] = npos

        # Set gripper grasp
        if gripper_id != -1:
            g = self._data.ctrl[gripper_id] / MAX_GRIPPER_COMMAND
            ng = np.clip(g + grasp_command, 0.0, 1.0)
            self._data.ctrl[gripper_id] = ng * MAX_GRIPPER_COMMAND

    def _compute_tau(self, is_right=False):
        site_id = self._right_pinch_site_id if is_right else self._left_pinch_site_id
        dof_ids = self._right_robot_dof_ids if is_right else self._left_robot_dof_ids
        mocap_id = 1 if is_right else 0
        home_pos = self._right_home_position if is_right else self._left_home_position

        if self._model.nmocap <= mocap_id:
            return np.zeros(len(dof_ids))

        return opspace(
            model=self._model,
            data=self._data,
            site_id=site_id,
            dof_ids=dof_ids,
            pos=self._data.mocap_pos[mocap_id],
            ori=self._data.mocap_quat[mocap_id],
            joint=home_pos,
            gravity_comp=True,
        )

    def get_robot_state(self):
        state_left = self._get_robot_state_single(is_right=False)
        state_right = self._get_robot_state_single(is_right=True)
        return np.concatenate([state_left, state_right])

    def _get_robot_state_single(self, is_right=False):
        site_id = self._right_pinch_site_id if is_right else self._left_pinch_site_id
        dof_ids = self._right_robot_dof_ids if is_right else self._left_robot_dof_ids

        if site_id != -1:
            tcp_pos = self._data.site(site_id).xpos
        else:
            tcp_pos = np.zeros(3)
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
        ctrl_id = self._right_gripper_ctrl_id if is_right else self._left_gripper_ctrl_id
        if ctrl_id != -1:
            return np.array([self._data.ctrl[ctrl_id]], dtype=np.float32)
        return np.array([0.0], dtype=np.float32)
