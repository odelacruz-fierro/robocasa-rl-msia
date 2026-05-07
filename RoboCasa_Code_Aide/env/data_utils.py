# Standard library imports
import glob
import json
import os
from pathlib import Path

# Third-party imports
import numpy as np
import pandas as pd
import torch

# RoboCasa imports
from robocasa.scripts.dataset_scripts.playback_dataset import reset_to

from robocasa.utils.lerobot_utils import (
    get_episode_meta,
    get_episode_model_xml,
    get_episode_states,
)


def load_expert_data(dataset_path, num_episodes=500):
    """
    Load proprioceptive observations and actions from LeRobot parquet episodes.

    Returns:
        X: torch.Tensor of shape (N, obs_dim)
        Y: torch.Tensor of shape (N, action_dim)
    """

    all_obs = []
    all_actions = []
    
    # Locate all parquet files in the lerobot chunk directory
    parquet_files = sorted(glob.glob(os.path.join(dataset_path, "episode_*.parquet")))
    files_to_load = parquet_files[:num_episodes]
    
    if not files_to_load:
        raise FileNotFoundError(f"No parquet files found in {dataset_path}")

    print(f"--- Loading {len(files_to_load)} Episodes ---")
    for f in files_to_load:
        df = pd.read_parquet(f)
        
        # observation.state is a list/array of 16 numbers
        obs = np.stack(df["observation.state"].values)
        # action is a list/array of 12 numbers
        actions = np.stack(df["action"].values)
        
        all_obs.append(obs)
        all_actions.append(actions)
        
    X = np.concatenate(all_obs).astype(np.float32)
    Y = np.concatenate(all_actions).astype(np.float32)
    
    print(f"Total Samples: {len(X)}")
    return torch.from_numpy(X), torch.from_numpy(Y)

def load_expert_data_with_obj(dataset_dir, raw_env, num_episodes=500):

    """
    Load expert demonstrations augmented with object-centric observations.

    Replays simulator states to reconstruct object poses and relative
    features not stored directly in the parquet dataset.

    Returns:
        X: torch.Tensor of shape (N, 30)
        Y: torch.Tensor of shape (N, 12)
    """

    dataset_dir = Path(dataset_dir)  
    extras_dir = dataset_dir / "extras"  
    ep_dirs = sorted(extras_dir.glob("episode_*"))[:num_episodes]  
  
    proprio_keys = [  
        "robot0_base_pos", "robot0_base_quat",  
        "robot0_base_to_eef_pos", "robot0_base_to_eef_quat",  
        "robot0_gripper_qpos",  
    ]  
    obj_keys = ["obj_pos", "obj_quat", "obj_to_robot0_eef_pos", "obj_to_robot0_eef_quat"]  
    all_keys = proprio_keys + obj_keys  # 16 + 14 = 30 dims  
  
    all_obs, all_actions = [], []  
  
    for ep_num, ep_dir in enumerate(ep_dirs):  
        states  = get_episode_states(dataset_dir, ep_num)  
        xml     = get_episode_model_xml(dataset_dir, ep_num)  
        ep_meta = get_episode_meta(dataset_dir, ep_num)  
  
        # Load actions from the corresponding parquet file  
        parquet_path = dataset_dir / "data" / "chunk-000" / f"episode_{ep_num:06d}.parquet"  
        if not parquet_path.exists():  
            print(f"Skipping ep {ep_num}: parquet not found")  
            continue  
        df = pd.read_parquet(parquet_path)  
        actions = np.stack(df["action"].values).astype(np.float32)  # (T, 12)  
  
        # Replay states to get augmented observations  
        initial_state = {  
            "states":  states[0],  
            "model":   xml,  
            "ep_meta": json.dumps(ep_meta),  
        }  
        reset_to(raw_env, initial_state)  
  
        ep_obs = []  
        for state in states:  
            raw_env.sim.set_state_from_flattened(state)  
            raw_env.sim.forward()  
            obs_dict = raw_env._get_observations(force_update=True)  
            obs_vec = np.concatenate(  
                [obs_dict[k].flatten() for k in all_keys]  
            ).astype(np.float32)  
            ep_obs.append(obs_vec)  
  
        ep_obs = np.array(ep_obs)  # (T, 30)  
  
        # states has T+1 entries (includes terminal), actions has T entries  
        # align: drop the last state if lengths differ  
        min_len = min(len(ep_obs), len(actions))  
        all_obs.append(ep_obs[:min_len])  
        all_actions.append(actions[:min_len])  
  
        if ep_num % 10 == 0:  
            print(f"Loaded episode {ep_num}/{len(ep_dirs)}")  
  
    X = np.concatenate(all_obs).astype(np.float32)  
    Y = np.concatenate(all_actions).astype(np.float32)  
    print(f"Total samples: {len(X)}, obs dim: {X.shape[1]}, action dim: {Y.shape[1]}") 

    return torch.from_numpy(X), torch.from_numpy(Y)


def lerobot_to_robosuite_action(lerobot_action: np.ndarray) -> np.ndarray:  
    """Convert LeRobot action format to robosuite/HDF5 format."""  
    # lerobot: [base_motion(4), control_mode(1), eef_pos(3), eef_rot(3), gripper_close(1)]  
    # robosuite: [eef_pos(3), eef_rot(3), gripper_close(1), base_motion(4), control_mode(1)]
    
    robosuite_action = np.zeros(12, dtype=np.float32)  
    robosuite_action[0:3]   = lerobot_action[5:8]    # eef_pos  
    robosuite_action[3:6]   = lerobot_action[8:11]   # eef_rot  
    robosuite_action[6:7]   = lerobot_action[11:12]  # gripper_close  
    robosuite_action[7:11]  = lerobot_action[0:4]    # base_motion  
    robosuite_action[11:12] = lerobot_action[4:5]    # control_mode  
    return robosuite_action