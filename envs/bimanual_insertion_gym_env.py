#!/usr/bin/env python

from typing import Any, Dict, Literal, Tuple
from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from gym_hil.mujoco_gym_env import GymRenderingSpec
from gym_hil.envs.bimanual_openarm_gym_env import BimanualOpenArmGymEnv

# Both arms use identical joint angles so that the mirrored base orientations
# (left: Rx(-90°), right: Rx(+90°)) produce world-space poses that are symmetric
# about the robot's Y=0 mid-plane.
#   J4=1.2:  elbow bent ~69 deg, avoids straight-arm singularity (range [0, 2.44])
#   All other joints at 0: natural forward-facing configuration
_LEFT_HOME_POSITION = np.asarray([0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0])
_LEFT_CARTESIAN_BOUNDS = np.asarray([[0.1, -0.2, 0.0], [0.4, 0.2, 0.4]])

_RIGHT_HOME_POSITION = np.asarray([0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0])
# Upper y bound set to 0.0 (not -0.2) so the home-position end-effector
# (y ≈ -0.16) stays inside bounds, preventing opspace vs null-space conflict.
_RIGHT_CARTESIAN_BOUNDS = np.asarray([[0.1, -0.6, 0.0], [0.4, 0.0, 0.4]])

_SAMPLING_BOUNDS = np.asarray([[0.2, -0.1], [0.3, 0.1]])


class BimanualInsertionGymEnv(BimanualOpenArmGymEnv):
    """Environment for Bimanual OpenArm robot picking up a cube."""

    def __init__(
        self,
        seed: int = 0,
        control_dt: float = 0.1,
        physics_dt: float = 0.002,
        render_spec: GymRenderingSpec = GymRenderingSpec(),
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        image_obs: bool = False,
        reward_type: str = "sparse",
        random_block_position: bool = False,
        xml_path: Path | None = None,
    ):
        self.reward_type = reward_type

        if xml_path is None:
            xml_path = Path(__file__).parent.parent / "assets" / "openarm_pick_scene.xml"

        super().__init__(
            xml_path=xml_path,
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            render_spec=render_spec,
            render_mode=render_mode,
            image_obs=image_obs,
            left_home_position=_LEFT_HOME_POSITION,
            left_cartesian_bounds=_LEFT_CARTESIAN_BOUNDS,
            left_joint_names=[f"openarm_left_joint{i}" for i in range(1, 8)],
            left_actuator_names=[f"left_joint{i}_ctrl" for i in range(1, 8)],
            left_gripper_actuator_name="left_finger1_ctrl",
            left_pinch_site_name="left_pinch",
            right_home_position=_RIGHT_HOME_POSITION,
            right_cartesian_bounds=_RIGHT_CARTESIAN_BOUNDS,
            right_joint_names=[f"openarm_right_joint{i}" for i in range(1, 8)],
            right_actuator_names=[f"right_joint{i}_ctrl" for i in range(1, 8)],
            right_gripper_actuator_name="right_finger1_ctrl",
            right_pinch_site_name="right_pinch",
        )

        try:
            block_half_z = self._model.geom("block").size[2]
            table_top_geom_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_GEOM, "table_top"
            )
            if table_top_geom_id != -1:
                body_id = self._model.geom_bodyid[table_top_geom_id]
                body_z = self._model.body_pos[body_id][2]
                geom_local_z = self._model.geom_pos[table_top_geom_id][2]
                # cylinder size[1] is half-height along z-axis
                table_half_h = self._model.geom_size[table_top_geom_id][1]
                self._block_z = body_z + geom_local_z + table_half_h + block_half_z
            else:
                self._block_z = block_half_z
        except KeyError:
            self._block_z = 0.02
            
        self._random_block_position = random_block_position

        agent_dim = self.get_robot_state().shape[0]
        agent_box = spaces.Box(-np.inf, np.inf, (agent_dim,), dtype=np.float32)
        env_box = spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)

        if self.image_obs:
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Dict(
                        {
                            "front": spaces.Box(
                                0,
                                255,
                                (self._render_specs.height, self._render_specs.width, 3),
                                dtype=np.uint8,
                            ),
                        }
                    ),
                    "agent_pos": agent_box,
                }
            )
        else:
            self.observation_space = spaces.Dict(
                {
                    "agent_pos": agent_box,
                    "environment_state": env_box,
                }
            )

    def reset(self, seed=None, **kwargs) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self._model, self._data)
        self.reset_robot()

        if self._random_block_position:
            block_xy = np.random.uniform(*_SAMPLING_BOUNDS)
        else:
            block_xy = np.asarray([0.25, 0.0])
            
        block_jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "block")
        if block_jnt_id != -1:
            self._data.qpos[self._model.jnt_qposadr[block_jnt_id]:self._model.jnt_qposadr[block_jnt_id]+3] = (*block_xy, self._block_z)
        
        mujoco.mj_forward(self._model, self._data)
        return self._compute_observation(), {}

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        self.apply_action(action)
        obs = self._compute_observation()
        rew = self._compute_reward()
        success = self._is_success()
        terminated = bool(success)
        return obs, rew, terminated, False, {"succeed": success}

    def _compute_observation(self) -> dict:
        robot_state = self.get_robot_state().astype(np.float32)
        block_pos = np.zeros(3, dtype=np.float32)
        sensor_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SENSOR, "block_pos")
        if sensor_id != -1:
            block_pos = self._data.sensor(sensor_id).data.astype(np.float32)

        if self.image_obs:
            frames = self.render()
            return {"pixels": {"front": frames[0]}, "agent_pos": robot_state}
        else:
            return {"agent_pos": robot_state, "environment_state": block_pos}

    def _compute_reward(self) -> float:
        return float(self._is_success())

    def _is_success(self) -> bool:
        return False