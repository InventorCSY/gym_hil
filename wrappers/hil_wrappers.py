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

import logging
import sys
import time
from typing import Literal

import gymnasium as gym
import numpy as np

from gym_hil.mujoco_gym_env import MAX_GRIPPER_COMMAND

# OpenArm bimanual uses position actuator with ctrlrange 0-0.044 (meters)
OPENARM_GRIPPER_CTRL_RANGE = 0.044

DEFAULT_EE_STEP_SIZE = {"x": 0.025, "y": 0.025, "z": 0.025}


class GripperPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = self.unwrapped.get_gripper_pose() / MAX_GRIPPER_COMMAND
        return obs, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        info["discrete_penalty"] = 0.0
        if (action[-1] < -0.5 and self.last_gripper_pos > 0.9) or (
            action[-1] > 0.5 and self.last_gripper_pos < 0.1
        ):
            info["discrete_penalty"] = self.penalty

        self.last_gripper_pos = self.unwrapped.get_gripper_pose() / MAX_GRIPPER_COMMAND
        return observation, reward, terminated, truncated, info

class EEActionWrapper(gym.ActionWrapper):
    def __init__(self, env, ee_action_step_size, use_gripper=False, num_arms=1):
        super().__init__(env)
        self.ee_action_step_size = ee_action_step_size
        self.use_gripper = use_gripper
        self.num_arms = num_arms

        self._ee_step_size = np.array(
            [
                ee_action_step_size["x"],
                ee_action_step_size["y"],
                ee_action_step_size["z"],
            ]
        )
        # Per arm: 3 (xyz) + 1 (gripper if enabled)
        num_actions_per_arm = 3 + (1 if self.use_gripper else 0)
        num_actions = num_actions_per_arm * self.num_arms

        action_space_bounds_min = np.tile(
            np.concatenate([-np.ones(3), [0.0] if self.use_gripper else []]),
            self.num_arms,
        )
        action_space_bounds_max = np.tile(
            np.concatenate([np.ones(3), [2.0] if self.use_gripper else []]),
            self.num_arms,
        )

        ee_action_space = gym.spaces.Box(
            low=action_space_bounds_min,
            high=action_space_bounds_max,
            shape=(num_actions,),
            dtype=np.float32,
        )
        self.action_space = ee_action_space

    def _expand_single_arm_action(self, action_chunk):
        """
        Convert a single arm's compact action to the 7D format expected by mujoco:
        [x, y, z, rx, ry, rz, gripper_open]
        """
        action_xyz = action_chunk[:3] * self._ee_step_size
        actions_orn = np.zeros(3)
        gripper_open_command = [action_chunk[-1] - 1.0] if self.use_gripper else [0.0]
        return np.concatenate([action_xyz, actions_orn, gripper_open_command])

    def action(self, action):
        """
        Mujoco env is expecting a 7D action per arm: [x, y, z, rx, ry, rz, gripper_open].
        For single arm: input is 3D or 4D, output is 7D.
        For dual arm:   input is 6D or 8D, output is 14D (left then right).
        """
        num_per_arm = 3 + (1 if self.use_gripper else 0)
        expanded = [
            self._expand_single_arm_action(action[i * num_per_arm : (i + 1) * num_per_arm])
            for i in range(self.num_arms)
        ]
        return np.concatenate(expanded)

class InputsControlWrapper(gym.Wrapper):
    """
    Wrapper that allows controlling a gym environment with a gamepad.

    This wrapper intercepts the step method and allows human input via gamepad
    to override the agent's actions when desired.
    """

    def __init__(
        self,
        env,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        use_gripper=False,
        auto_reset=False,
        input_threshold=0.001,
        use_gamepad=True,
        controller_config_path=None,
        num_arms=1,
    ):
        """
        Initialize the inputs controller wrapper.

        Args:
            env: The environment to wrap
            x_step_size: Base movement step size for X axis in meters
            y_step_size: Base movement step size for Y axis in meters
            z_step_size: Base movement step size for Z axis in meters
            use_gripper: Whether to use gripper control
            auto_reset: Whether to auto reset the environment when episode ends
            input_threshold: Minimum movement delta to consider as active input
            use_gamepad: Whether to use gamepad or keyboard control
            controller_config_path: Path to the controller configuration JSON file
            num_arms: Number of robot arms (gamepad action is mirrored to all arms)
        """
        super().__init__(env)
        self.num_arms = num_arms
        from gym_hil.wrappers.intervention_utils import (
            GamepadController,
            GamepadControllerHID,
            KeyboardController,
        )

        # use HidApi for macos
        if use_gamepad:
            if sys.platform == "darwin":
                self.controller = GamepadControllerHID(
                    x_step_size=x_step_size,
                    y_step_size=y_step_size,
                    z_step_size=z_step_size,
                )
            else:
                self.controller = GamepadController(
                    x_step_size=x_step_size,
                    y_step_size=y_step_size,
                    z_step_size=z_step_size,
                    config_path=controller_config_path,
                )
        else:
            self.controller = KeyboardController(
                x_step_size=x_step_size,
                y_step_size=y_step_size,
                z_step_size=z_step_size,
            )

        self.auto_reset = auto_reset
        self.use_gripper = use_gripper
        self.input_threshold = input_threshold
        self.controller.start()

    def get_gamepad_action(self):
        """
        Get the current action from the gamepad if any input is active.

        Returns:
            Tuple of (is_active, action, terminate_episode, success)
        """
        # Update the controller to get fresh inputs
        self.controller.update()

        # Get movement deltas from the controller
        deltas = self.controller.get_deltas()

        intervention_is_active = self.controller.should_intervene()

        # Handle single arm or mirrored control (returns 3 values)
        if len(deltas) == 3:
            delta_x, delta_y, delta_z = deltas
            gamepad_action = np.array([delta_x, delta_y, delta_z], dtype=np.float32)

            if self.use_gripper:
                gripper_command = self.controller.gripper_command()
                if gripper_command == "open":
                    gamepad_action = np.concatenate([gamepad_action, [2.0]])
                elif gripper_command == "close":
                    gamepad_action = np.concatenate([gamepad_action, [0.0]])
                else:
                    gamepad_action = np.concatenate([gamepad_action, [1.0]])

            if self.num_arms > 1:
                gamepad_action = np.tile(gamepad_action, self.num_arms)
        
        # Handle independent dual arm control (returns 6 values)
        else:
            actions_list = []
            gripper_commands = self.controller.gripper_command()
            
            for i in range(self.num_arms):
                # Extract xyz for this arm
                arm_deltas = deltas[i*3 : (i+1)*3]
                arm_action = list(arm_deltas)
                
                if self.use_gripper:
                    cmd = gripper_commands[i]
                    if cmd == "open": arm_action.append(2.0)
                    elif cmd == "close": arm_action.append(0.0)
                    else: arm_action.append(1.0)
                
                actions_list.append(np.array(arm_action, dtype=np.float32))
            
            gamepad_action = np.concatenate(actions_list)

        # Check episode ending buttons
        # We'll rely on controller.get_episode_end_status() which returns "success", "failure", or None
        episode_end_status = self.controller.get_episode_end_status()
        terminate_episode = episode_end_status is not None
        success = episode_end_status == "success"
        rerecord_episode = episode_end_status == "rerecord_episode"

        return (
            intervention_is_active,
            gamepad_action,
            terminate_episode,
            success,
            rerecord_episode,
        )

    def step(self, action):
        """
        Step the environment, using gamepad input to override actions when active.

        cfg.
            action: Original action from agent

        Returns:
            observation, reward, terminated, truncated, info
        """
        # Get gamepad state and action
        (
            is_intervention,
            gamepad_action,
            terminate_episode,
            success,
            rerecord_episode,
        ) = self.get_gamepad_action()

        # Update episode ending state if requested
        if terminate_episode:
            logging.info(f"Episode manually ended: {'SUCCESS' if success else 'FAILURE'}")

        if is_intervention:
            action = gamepad_action

        # Step the environment
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Add episode ending if requested via gamepad
        terminated = terminated or truncated or terminate_episode

        if success:
            reward = 1.0
            logging.info("Episode ended successfully with reward 1.0")

        info["is_intervention"] = is_intervention
        action_intervention = action

        info["teleop_action"] = action_intervention
        info["rerecord_episode"] = rerecord_episode

        # If episode ended, reset the state
        if terminated or truncated:
            # Add success/failure information to info dict
            info["next.success"] = success

            # Auto reset if configured
            if self.auto_reset:
                obs, reset_info = self.reset()
                info.update(reset_info)

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """Reset the environment."""
        self.controller.reset()
        return self.env.reset(**kwargs)

    def close(self):
        """Clean up resources when environment closes."""
        # Stop the controller
        if hasattr(self, "controller"):
            self.controller.stop()

        # Call the parent close method
        return self.env.close()

class BimanualEEActionWrapper(gym.ActionWrapper):
    """Simplify the 14-D bimanual action to 6-D or 8-D (xyz per arm ± grippers).

    Input (use_gripper=False):
        [left_dx, left_dy, left_dz, right_dx, right_dy, right_dz]  (6-D)

    Input (use_gripper=True):
        [left_dx, left_dy, left_dz, left_grip,
         right_dx, right_dy, right_dz, right_grip]  (8-D)

    Output → 14-D action expected by BimanualViperXGymEnv.

    Gripper channels (``gripper_command_convention``):
        - ``teleop``: HIL keyboard/gamepad convention, gripper ∈ [0, 2] (close / hold / open).
          Mapped to internal Mujoco command via ``g - 1`` → [-1, 1].
        - ``policy``: learned policy convention (e.g. SAC tanh), gripper ∈ [-1, 1], used directly
          as internal command (clipped). ``BimanualInputsControlWrapper`` remaps teleop to this space.
    """

    def __init__(
        self,
        env,
        ee_action_step_size,
        use_gripper=False,
        gripper_command_convention: Literal["teleop", "policy"] = "teleop",
    ):
        super().__init__(env)
        self.use_gripper = use_gripper
        if gripper_command_convention not in ("teleop", "policy"):
            raise ValueError(
                "gripper_command_convention must be 'teleop' or 'policy', "
                f"got {gripper_command_convention!r}"
            )
        self.gripper_command_convention = gripper_command_convention
        self._ee_step_size = np.array([
            ee_action_step_size["x"],
            ee_action_step_size["y"],
            ee_action_step_size["z"],
        ])

        if use_gripper:
            if gripper_command_convention == "policy":
                low = np.array([-1, -1, -1, -1, -1, -1, -1, -1], dtype=np.float32)
                high = np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
            else:
                low = np.array([-1, -1, -1, 0, -1, -1, -1, 0], dtype=np.float32)
                high = np.array([1, 1, 1, 2, 1, 1, 1, 2], dtype=np.float32)
        else:
            low = -np.ones(6, dtype=np.float32)
            high = np.ones(6, dtype=np.float32)

        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def action(self, action):
        if self.use_gripper:
            left_xyz = action[0:3] * self._ee_step_size
            right_xyz = action[4:7] * self._ee_step_size
            if self.gripper_command_convention == "policy":
                left_grip = float(np.clip(action[3], -1.0, 1.0))
                right_grip = float(np.clip(action[7], -1.0, 1.0))
            else:
                left_grip = action[3] - 1.0  # [0,2] → [-1,1]
                right_grip = action[7] - 1.0
        else:
            left_xyz = action[0:3] * self._ee_step_size
            left_grip = 0.0
            right_xyz = action[3:6] * self._ee_step_size
            right_grip = 0.0

        return np.concatenate([
            left_xyz, np.zeros(3), [left_grip],
            right_xyz, np.zeros(3), [right_grip],
        ]).astype(np.float32)

class BimanualInputsControlWrapper(gym.Wrapper):
    """HIL wrapper for bimanual environments.

    A single gamepad controls one arm at a time.  Press the designated
    toggle button (LB by default) to switch the *active arm* between left
    and right.  The inactive arm receives zero deltas.
    """

    def __init__(
        self,
        env,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        use_gripper=False,
        auto_reset=False,
        use_gamepad=True,
        controller_config_path=None,
    ):
        super().__init__(env)
        from gym_hil.wrappers.intervention_utils import (
            GamepadController,
            GamepadControllerHID,
            KeyboardController,
        )

        if use_gamepad:
            if sys.platform == "darwin":
                self.controller = GamepadControllerHID(
                    x_step_size=x_step_size,
                    y_step_size=y_step_size,
                    z_step_size=z_step_size,
                )
            else:
                self.controller = GamepadController(
                    x_step_size=x_step_size,
                    y_step_size=y_step_size,
                    z_step_size=z_step_size,
                    config_path=controller_config_path,
                )
        else:
            self.controller = KeyboardController(
                x_step_size=x_step_size,
                y_step_size=y_step_size,
                z_step_size=z_step_size,
            )

        self.auto_reset = auto_reset
        self.use_gripper = use_gripper
        self._active_arm = "left"
        self.controller.start()
        print(f"Currently controlling: {self._active_arm} arm")

    def _inner_gripper_convention(self) -> str:
        """Match ``BimanualEEActionWrapper.gripper_command_convention`` (teleop vs policy)."""
        return getattr(self.env, "gripper_command_convention", "teleop")

    def _build_bimanual_action(self):
        self.controller.update()
        if self.controller.get_toggle_arm_requested():
            self.toggle_active_arm()
        dx, dy, dz = self.controller.get_deltas()
        intervention_is_active = self.controller.should_intervene()

        arm_action = np.array([dx, dy, dz], dtype=np.float32)
        grip_cmd = 1.0  # neutral in teleop [0,2]; remapped below for policy
        if self.use_gripper:
            gc = self.controller.gripper_command()
            if gc == "open":
                grip_cmd = 2.0
            elif gc == "close":
                grip_cmd = 0.0

        conv = self._inner_gripper_convention()
        if self.use_gripper:
            single = np.concatenate([arm_action, [grip_cmd]]).astype(np.float32)
            if conv == "policy":
                single = single.copy()
                single[3] = grip_cmd - 1.0
            zero = (
                np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                if conv == "policy"
                else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            )
        else:
            single = arm_action
            zero = np.zeros(3, dtype=np.float32)

        if self._active_arm == "left":
            bimanual = np.concatenate([single, zero])
        else:
            bimanual = np.concatenate([zero, single])

        episode_end_status = self.controller.get_episode_end_status()
        terminate_episode = episode_end_status is not None
        success = episode_end_status == "success"
        rerecord = episode_end_status == "rerecord_episode"

        return intervention_is_active, bimanual, terminate_episode, success, rerecord

    def toggle_active_arm(self):
        self._active_arm = "right" if self._active_arm == "left" else "left"
        logging.info(f"Active arm toggled to: {self._active_arm}")
        print(f"Currently controlling: {self._active_arm} arm")

    def step(self, action):
        is_intervention, bi_action, terminate, success, rerecord = self._build_bimanual_action()

        if terminate:
            logging.info(f"Episode manually ended: {'SUCCESS' if success else 'FAILURE'}")

        if is_intervention:
            action = bi_action

        obs, reward, terminated, truncated, info = self.env.step(action)

        terminated = terminated or truncated or terminate
        if success:
            reward = 1.0

        info["is_intervention"] = is_intervention
        info["teleop_action"] = action
        info["rerecord_episode"] = rerecord
        info["active_arm"] = self._active_arm

        if terminated or truncated:
            info["next.success"] = success
            if self.auto_reset:
                obs, reset_info = self.reset()
                info.update(reset_info)

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        self.controller.blocked = True
        self.controller.reset()
        self._active_arm = "left"
        print(f"Currently controlling: {self._active_arm} arm")
        result = self.env.reset(**kwargs)
        self.controller.blocked = False
        return result

    def close(self):
        if hasattr(self, "controller"):
            self.controller.stop()
        return self.env.close()

class BimanualGripperPenaltyWrapper(gym.Wrapper):
    """Gripper penalty wrapper adapted for bimanual environments.
    OpenArm gripper returns raw ctrl 0-0.044, normalized to 0-1 for comparison.
    """

    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        self.penalty = penalty
        self._last_left_grip = None
        self._last_right_grip = None

    def _normalize_grip(self, raw_grip):
        """Normalize OpenArm gripper ctrl (0-0.044) to 0-1."""
        return raw_grip / OPENARM_GRIPPER_CTRL_RANGE

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_left_grip = self._normalize_grip(self.unwrapped.get_gripper_pose("left")[0])
        self._last_right_grip = self._normalize_grip(self.unwrapped.get_gripper_pose("right")[0])
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        info["discrete_penalty"] = 0.0
        left_grip_action = action[3] if len(action) >= 8 else 0.0
        right_grip_action = action[7] if len(action) >= 8 else 0.0

        if (left_grip_action < -0.5 and self._last_left_grip > 0.9) or \
           (left_grip_action > 0.5 and self._last_left_grip < 0.1):
            info["discrete_penalty"] += self.penalty
        if (right_grip_action < -0.5 and self._last_right_grip > 0.9) or \
           (right_grip_action > 0.5 and self._last_right_grip < 0.1):
            info["discrete_penalty"] += self.penalty

        self._last_left_grip = self._normalize_grip(self.unwrapped.get_gripper_pose("left")[0])
        self._last_right_grip = self._normalize_grip(self.unwrapped.get_gripper_pose("right")[0])
        return obs, reward, terminated, truncated, info

class ResetDelayWrapper(gym.Wrapper):
    """
    Wrapper that adds a time delay when resetting the environment.

    This can be useful for adding a pause between episodes to allow for human observation.
    """

    def __init__(self, env, delay_seconds=1.0):
        """
        Initialize the time delay reset wrapper.

        Args:
            env: The environment to wrap
            delay_seconds: The number of seconds to delay during reset
        """
        super().__init__(env)
        self.delay_seconds = delay_seconds

    def reset(self, **kwargs):
        """Reset the environment with a time delay."""
        # Add the time delay
        logging.info(f"Reset delay of {self.delay_seconds} seconds")
        time.sleep(self.delay_seconds)

        # Call the parent reset method
        return self.env.reset(**kwargs)
