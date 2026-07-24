from typing import Any, Dict, List, Tuple, Optional

import gymnasium as gym
import numpy as np

from godot_rl.core.godot_env import GodotEnv
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv

# Allows using SB3 to train multiple policies. Used with "MultiServerSync" node on the plugin side.


class SBGMultiSyncEnv(StableBaselinesGodotEnv):
    def __init__(self, env_path: Optional[str] = None, n_parallel: int = 1, n_policies: int = 2, seed: int = 0, **kwargs) -> None:
        # If we are doing editor training, n_parallel must be 1
        # if env_path is None and n_parallel > 1:
        #     raise ValueError("You must provide the path to a exported game executable if n_parallel > 1")

        # Define the default port
        port = kwargs.pop("port", GodotEnv.DEFAULT_PORT)

        # Create a list of GodotEnv instances
        self.envs = [
            GodotEnv(
                env_path=env_path,
                convert_action_space=True,
                port=port + p * n_policies,
                seed=seed + p,
                **kwargs,
            )
            for p in range(n_parallel)
        ]

        # Store the number of parallel environments
        self.n_parallel = n_parallel

        # Check the action space for validity
        self._check_valid_action_space()

        # Initialize the results holder
        self.results = None

    def get_agent_policy_name(self) -> str:
        return self.envs[0].agent_policy_names[0]