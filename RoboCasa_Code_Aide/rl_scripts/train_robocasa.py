"""
PPO Training Script for Robocasa PnPCounterToCab
"""

import argparse
import os
import sys
import numpy as np

# Add parent directory to path to import env module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import MyPnPCounterToBowl, MyMicrowavePressButton, PnPBowl, Float32Wrapper, FixedObsWrapper
import robosuite
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers.gym_wrapper import GymWrapper
from stable_baselines3 import TQC
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import ProgressBarCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env


def make_env(args, rank):
    """
    Utility function for multiprocessed env.
    
    :param task_name: the task class name
    :param rank: index of the subprocess
    :param seed: the inital seed for RNG
    """
    def _init():
        # Define Environment
        if args.task == "PnPCounterToBowl":
            env_cls = MyPnPCounterToBowl
            env_kwargs={} #pas de behavior pour PnP
        elif args.task == "PnPBowl":
            env_cls = PnPBowl
            env_kwargs={} #pas de behavior pour PnP
        elif args.task == "MicrowavePressButton":
            env_cls = MyMicrowavePressButton
            env_kwargs={"behavior":"turn_on"}
        else:
            raise ValueError(f"Task {args.task} not supported")

        robots = "PandaOmron" # Default robot
        controller_config = load_composite_controller_config(
            controller=None,
            robot=robots,
        )
        if args.headless:
            has_renderer = False
        else:
            has_renderer = True
        env = env_cls(
            robots=robots,
            controller_configs=controller_config,
            use_camera_obs=False, 
            has_renderer=has_renderer, 
            has_offscreen_renderer=False,
            reward_shaping=True, 
            control_freq=20,
            renderer="mjviewer",
            # render_camera="robot0_robotview", # avoiding 'robot0_agentview_center' error
            ignore_done=False,
            seed=args.seed, 
            horizon=500,
            **env_kwargs
        )
        
        env.reset()

        # Wrap with GymWrapper
        # NOTE: Using keys=None due to a bug in RoboCasa's GymWrapper where explicit keys
        # cause observation space to not match actual observations. With keys=None, the
        # wrapper correctly handles the observation space.
        env = GymWrapper(env, keys=None)
        env = Float32Wrapper(env)

        # Compute target_size dynamically from a sample reset
        sample_obs = env.reset()
        if isinstance(sample_obs, tuple):
            sample_obs = sample_obs[0]
        target_size = np.asarray(sample_obs).size

        env = FixedObsWrapper(env, target_size=target_size)

        # Wrap with Monitor for SB3 logging
        log_dir = f"/tmp/gym/{rank}"
        os.makedirs(log_dir, exist_ok=True)
        env = Monitor(env, log_dir)
        
        env.reset(seed=args.seed)
        return env
    return _init

def main():
    parser = argparse.ArgumentParser(description="Training for Robocasa")
    parser.add_argument("--n_envs", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--task", type=str, default="PnPCounterToBowl", help="Task name")
    parser.add_argument("--headless", action="store_true", default=True, help="Run without renderer")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--steps", type=int, default=50_000, help="Number of training steps")
    parser.add_argument("--device", type=str, default="cpu", help="Device for training")    

    args = parser.parse_args()
    
    # Create Vectorized Environment
    # Create a list of environment factories, one for each parallel environment
    env_fns = [make_env(args, i) for i in range(args.n_envs)]
    model_name = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "sac")
    if args.n_envs > 1:
        env = SubprocVecEnv(env_fns)
    else:
        env = DummyVecEnv(env_fns)

    # Define Model
    if args.task == "PnPCounterToBowl":
        model = SAC(
            env=env,
            policy='MlpPolicy',
            learning_rate=1e-4,
            device=args.device,
            buffer_size=1_000_000,
            batch_size=512,
            ent_coef='auto',
            target_entropy='auto',
            train_freq=(1,"step"),
            gradient_steps=args.n_envs,
            learning_starts=10000,
            tau=0.005,
            gamma=0.95,
            verbose=1,
        )
    elif args.task == "PnPBowl":
        model = TQC(
            env=env,
            policy="MlpPolicy",
            learning_rate=3.0e-4,
            device=args.device,
            buffer_size=1_000_000,
            batch_size=256,
            ent_coef='auto_0.1',
            target_entropy='auto',
            train_freq=args.n_evs,
            gradient_steps=args.n_envs,
            learning_starts=10_000,
            tau=0.03,
            gamma=0.99,
            top_quantiles_to_drop_per_net=2,
            policy_kwargs=dict(n_quantiles=25, n_critics=5),
            seed=args.seed,
            verbose=1,
        )
    elif args.task == "MicrowavePressButton":
        model = TQC(
            env=env,
            policy="MlpPolicy",
            learning_rate=3e-4,
            device=args.device,
            buffer_size=1_000_000,
            batch_size=2048,
            ent_coef="auto",
            target_entropy="auto",
            train_freq=args.n_envs,
            gradient_steps=2*args.n_envs,  # 4 updates GPU par step env → ~60-70% GPU
            learning_starts=args.n_envs*500/2, #1000 avec 1 environnement
            tau=0.005,
            gamma=0.99,
            top_quantiles_to_drop_per_net=2,   # TQC-specific: truncate top quantiles to reduce overestimation
            policy_kwargs=dict(
                n_quantiles=25,              # TQC-specific: number of quantiles per critic
                n_critics=2,                 # number of critic networks
            ),
            verbose=1,
        )

    model.learn(total_timesteps=args.steps, callback=ProgressBarCallback())
    # saving the model to a file
    os.makedirs(os.path.dirname(model_name), exist_ok=True)
    model.save(model_name)

if __name__ == "__main__":
    main()