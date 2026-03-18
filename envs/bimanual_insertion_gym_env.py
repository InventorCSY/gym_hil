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
_LEFT_HOME_POSITION = np.asarray([np.pi/4 , 0, 0, np.pi/2, 0.0, 0.0, -np.pi/4])
_LEFT_CARTESIAN_BOUNDS = np.asarray([[0.1, -0.3, 0.0], [0.4, 0.3, 0.6]])

_RIGHT_HOME_POSITION = np.asarray([-np.pi/4, 0.0, 0.0, np.pi/2, 0.0, 0.0, np.pi/4])
# Upper y bound set to 0.0 (not -0.2) so the home-position end-effector
# (y ≈ -0.16) stays inside bounds, preventing opspace vs null-space conflict.
_RIGHT_CARTESIAN_BOUNDS = np.asarray([[0.1, -0.6, 0.0], [0.4, 0.0, 0.6]])

_SAMPLING_BOUNDS = np.asarray([[0.2, -0.2], [0.3, 0.2]])

# Peg initial quaternion in the XML: quat="0.7071068 0 -0.7071068 0"
_PEG_INIT_QUAT = np.asarray([0.7071068, 0.0, -0.7071068, 0.0])
_PEG_INIT_XY = np.asarray([0.28, 0.08])
_SOCKET_INIT_XY = np.asarray([0.28, -0.08])
_OBJECTS_INIT_Z = 0.36

# Collision geom names for each arm's fingers (from openarm_bimanual.xml)
_LEFT_FINGER_GEOMS = frozenset([
    "openarm_left_right_finger_collision",
    "openarm_left_left_finger_collision",
])
_RIGHT_FINGER_GEOMS = frozenset([
    "openarm_right_right_finger_collision",
    "openarm_right_left_finger_collision",
])
# Socket is made of 4 surrounding plates; pin is the target inside
_SOCKET_GEOMS = frozenset(["socket-1", "socket-2", "socket-3", "socket-4"])
_PEG_GEOM = "red_peg"
_PIN_GEOM = "pin"
_TABLE_GEOM = "table_top"


class BimanualInsertionGymEnv(BimanualOpenArmGymEnv):
    """Bimanual OpenArm peg-in-socket insertion task.

    Right arm grasps the red peg; left arm grasps the blue socket.
    The goal is to insert the peg into the socket until it touches the inner pin.

    Staged sparse reward (0–4):
        0 – initial state
        1 – both grippers have contact with their respective object
        2 – both objects lifted off the table
        3 – peg and socket are in contact (approaching insertion)
        4 – peg touches the inner pin (successful insertion)

    Dense reward (optional):
        Weighted sum of proximity terms and insertion bonus.
    """

    def __init__(
        self,
        seed: int = 0,
        control_dt: float = 0.1,
        physics_dt: float = 0.002,
        render_spec: GymRenderingSpec = GymRenderingSpec(),  # noqa: B008
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        image_obs: bool = False,
        reward_type: str = "sparse",
        random_block_position: bool = False,
        xml_path: Path | None = None,
    ):
        self.reward_type = reward_type
        self._random_block_position = random_block_position

        if xml_path is None:
            xml_path = Path(__file__).parent.parent / "assets" / "openarm_insertion_scene.xml"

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
            right_home_position=_RIGHT_HOME_POSITION,
            right_cartesian_bounds=_RIGHT_CARTESIAN_BOUNDS,
        )

        agent_dim = self.get_robot_state().shape[0]
        agent_box = spaces.Box(-np.inf, np.inf, (agent_dim,), dtype=np.float32)
        # environment_state: peg_pos (3) + socket_pos (3)
        env_box = spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32)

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
                            "left_wrist": spaces.Box(
                                0,
                                255,
                                (self._render_specs.height, self._render_specs.width, 3),
                                dtype=np.uint8,
                            ),
                            "right_wrist": spaces.Box(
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

        # Reset peg (right arm target)
        peg_jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "red_peg_joint")
        if peg_jnt_id != -1:
            adr = self._model.jnt_qposadr[peg_jnt_id]
            peg_xy = np.random.uniform(*_SAMPLING_BOUNDS) if self._random_block_position else _PEG_INIT_XY
            self._data.qpos[adr:adr + 3] = (*peg_xy, _OBJECTS_INIT_Z)
            self._data.qpos[adr + 3:adr + 7] = _PEG_INIT_QUAT

        # Reset socket (left arm target)
        socket_jnt_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "blue_socket_joint")
        if socket_jnt_id != -1:
            adr = self._model.jnt_qposadr[socket_jnt_id]
            socket_xy = np.random.uniform(*_SAMPLING_BOUNDS) if self._random_block_position else _SOCKET_INIT_XY
            self._data.qpos[adr:adr + 3] = (*socket_xy, _OBJECTS_INIT_Z)
            self._data.qpos[adr + 3:adr + 7] = _PEG_INIT_QUAT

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

        peg_pos = np.zeros(3, dtype=np.float32)
        socket_pos = np.zeros(3, dtype=np.float32)
        peg_sensor_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SENSOR, "peg_pos")
        if peg_sensor_id != -1:
            peg_pos = self._data.sensor(peg_sensor_id).data.astype(np.float32)
        socket_sensor_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SENSOR, "socket_pos")
        if socket_sensor_id != -1:
            socket_pos = self._data.sensor(socket_sensor_id).data.astype(np.float32)

        if self.image_obs:
            frames = self.render()
            return {
                "pixels": {"front": frames[0], "left_wrist": frames[1], "right_wrist": frames[2]},
                "agent_pos": robot_state,
            }
        else:
            return {
                "agent_pos": robot_state,
                "environment_state": np.concatenate([peg_pos, socket_pos]),
            }

    # ------------------------------------------------------------------
    # Contact helpers
    # ------------------------------------------------------------------

    def _get_contact_pairs(self) -> set:
        """Return the set of all active (geom_name_a, geom_name_b) contact pairs.

        Both orderings are included so callers can use a single membership test.
        """
        pairs = set()
        for i in range(self._data.ncon):
            id1 = self._data.contact[i].geom1
            id2 = self._data.contact[i].geom2
            n1 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, id1) or ""
            n2 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, id2) or ""
            pairs.add((n1, n2))
            pairs.add((n2, n1))
        return pairs

    @staticmethod
    def _any_contact(contact_pairs: set, geoms_a, geoms_b) -> bool:
        """True if any geom in geoms_a is in contact with any geom in geoms_b."""
        return any((a, b) in contact_pairs for a in geoms_a for b in geoms_b)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _compute_reward(self) -> float:
        if self.reward_type == "dense":
            return self._compute_dense_reward()
        return float(self._compute_staged_reward())

    def _compute_staged_reward(self) -> int:
        """Staged sparse reward 0–4 tracking insertion progress via contact pairs.

        Stage 1 – right gripper touches peg AND left gripper touches socket
        Stage 2 – both objects lifted off the table
        Stage 3 – peg contacts the socket body (alignment achieved)
        Stage 4 – peg contacts the inner pin (successful insertion)
        """
        cp = self._get_contact_pairs()

        touch_right = self._any_contact(cp, _RIGHT_FINGER_GEOMS, {_PEG_GEOM})
        touch_left = self._any_contact(cp, _LEFT_FINGER_GEOMS, _SOCKET_GEOMS)
        peg_on_table = self._any_contact(cp, {_PEG_GEOM}, {_TABLE_GEOM})
        socket_on_table = self._any_contact(cp, _SOCKET_GEOMS, {_TABLE_GEOM})
        peg_touch_socket = self._any_contact(cp, {_PEG_GEOM}, _SOCKET_GEOMS)
        pin_touched = (_PEG_GEOM, _PIN_GEOM) in cp

        reward = 0
        if touch_right and touch_left:                                          # both grasped
            reward = 1
        if touch_right and touch_left and not peg_on_table and not socket_on_table:  # both lifted
            reward = 2
        if peg_touch_socket and not peg_on_table and not socket_on_table:       # peg meets socket
            reward = 3
        if pin_touched:                                                         # successful insertion
            reward = 4
        return reward

    def _compute_dense_reward(self) -> float:
        """Dense reward combining four weighted terms.

        r_right  (0.2): right TCP proximity to peg     – guides approach
        r_left   (0.2): left TCP proximity to socket   – guides approach
        r_align  (0.4): peg-socket distance            – guides assembly
        r_insert (0.2): binary bonus for pin contact   – rewards success
        """
        peg_pos = self._data.sensor("peg_pos").data
        socket_pos = self._data.sensor("socket_pos").data
        right_tcp = self._data.site(self._right_pinch_site_id).xpos
        left_tcp = self._data.site(self._left_pinch_site_id).xpos

        r_right = float(np.exp(-20.0 * np.linalg.norm(peg_pos - right_tcp)))
        r_left = float(np.exp(-20.0 * np.linalg.norm(socket_pos - left_tcp)))
        r_align = float(np.exp(-20.0 * np.linalg.norm(peg_pos - socket_pos)))

        cp = self._get_contact_pairs()
        r_insert = float((_PEG_GEOM, _PIN_GEOM) in cp)

        return 0.2 * r_right + 0.2 * r_left + 0.4 * r_align + 0.2 * r_insert

    def _is_success(self) -> bool:
        """Task succeeds when the peg is fully inserted (touching the inner pin)."""
        cp = self._get_contact_pairs()
        return (_PEG_GEOM, _PIN_GEOM) in cp
