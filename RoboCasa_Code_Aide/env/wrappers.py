import numpy as np
import gymnasium as gym


class Float32Wrapper(gym.ObservationWrapper):
    """Cast observations to float32 for MPS (Apple Silicon) compatibility."""
    def __init__(self, env):
        super().__init__(env)
        low = env.observation_space.low.astype(np.float32)
        high = env.observation_space.high.astype(np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        return obs.astype(np.float32)

class FixedObsWrapper(gym.Wrapper):
    """Force l'observation à toujours avoir la même taille."""
    def __init__(self, env, target_size=96):
        super().__init__(env)
        self.target_size = target_size
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(target_size,),
            dtype=np.float32
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._fix(obs), info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        return self._fix(obs), reward, done, truncated, info

    def _fix(self, obs):
        size = obs.shape[0]
        if size < self.target_size:
            # Compléter avec des zéros si trop petit
            obs = np.concatenate([obs, np.zeros(self.target_size - size, dtype=np.float32)])
        return obs[:self.target_size].astype(np.float32)
    
class HorizonDoneWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, horizon: int = 350) -> None:
        super().__init__(env)
        self._step_count: int = 0
        self._horizon: int = horizon

    def reset(self, **kwargs):
        self._step_count = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        if self._step_count >= self._horizon:
            truncated = True
            self._step_count = 0
        return obs, reward, terminated, truncated, info
    
class InfoWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        raw_env = self.env
        while hasattr(raw_env, 'env'):
            raw_env = raw_env.env

        # Vérifier que c'est bien un env microwave
        if not hasattr(raw_env, '_get_microwave'):
            return obs, reward, done, truncated, info

        try:
            microwave = raw_env._get_microwave()
            button_id = raw_env.sim.model.geom_name2id(
                "{}start_button".format(microwave.naming_prefix)
            )
            button_pos  = raw_env.sim.data.geom_xpos[button_id]   # pylint: disable=no-member
            gripper_pos = raw_env.sim.data.site_xpos[              # pylint: disable=no-member
                raw_env.robots[0].eef_site_id["right"]
            ]
            info["button_distance"] = float(np.linalg.norm(gripper_pos - button_pos))
        except Exception as e:
            pass

        return obs, reward, done, truncated, info