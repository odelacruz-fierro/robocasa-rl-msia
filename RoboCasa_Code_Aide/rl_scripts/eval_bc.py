# Standard library imports
import argparse
import json
import os
from pathlib import Path


# Third-party imports
import imageio
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# RoboCasa imports
from robosuite.wrappers.gym_wrapper import GymWrapper
from robocasa.scripts.dataset_scripts.playback_dataset import reset_to 
from robocasa.utils.lerobot_utils import ( 
    get_env_metadata,
    get_episode_states,
    get_episode_model_xml,
    get_episode_meta  
)

# Custom imports
from env import (
    MyPnPCounterToCab, 
    SimpleBC, 
    SimpleBC2, 
    Float32Wrapper,
    lerobot_to_robosuite_action
)



# List of camera views
VIZ_CAMERAS = ["robot0_agentview_center", "robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]

def render_tiled_frame(raw_env, camera_names=VIZ_CAMERAS, width=256, height=256):

    cols, rows = 2, (len(camera_names) + 1) // 2
    tile_rows = []
    for r in range(rows):
        row_frames = []
        for c in range(cols):
            idx = r * cols + c
            if idx < len(camera_names):
                frame = np.flipud(raw_env.sim.render(camera_name=camera_names[idx], width=width, height=height, depth=False))
            else:
                frame = np.zeros((height, width, 3), dtype=np.uint8)
            row_frames.append(frame)
        tile_rows.append(np.concatenate(row_frames, axis=1))
    return np.concatenate(tile_rows, axis=0)


def main():
    # -------------------------------------------
    # Command line interface
    # -------------------------------------------
    parser = argparse.ArgumentParser(description="MLP Behavioral Cloning - Training pipeline")
    
    # Select training dataset
    # robot_only: 16-dim proprioceptive observation (no object state)  
    # robot_w_obs: 30-dim observation (16 proprio + 14 object state)
    parser.add_argument("--dataset", type=str, default="robot_only")
    parser.add_argument("--episodes", type=int, default=5)

    args = parser.parse_args()

    model_path = None
    if args.dataset == "robot_only":
        # 16-dim (robot observation space) + 12-dim (actions)
        #model_path = "./models/bc_model_robot_only_no_cv.pth"
        model_path = "./models/bc_model_robot_only_w_cv.pth"
        print(f"\n********** {model_path}\n")

    elif args.dataset == "robot_w_obs":
        # 30-dim (robot + objects observation space) + 12-dim (actions)
        #model_path = "./models/bc_model_robot_w_obs_no_cv.pth"
        model_path = "./models/bc_model_robot_w_obs_w_cv.pth"
        print(f"\n********** {model_path}\n")
        

    # -------------------------------------------------
    # /!\ Please adapt the paths below according
    # to your own installation folder architecture.
    # -------------------------------------------------
    # Dataset
    DATASET_DIR = "external/robocasa/datasets/v1.0/target/atomic/PickPlaceCounterToCabinet/20250811/lerobot"
    # Directory containing episode_*.parquet files
    DATASET_PATH = "external/robocasa/datasets/v1.0/target/atomic/PickPlaceCounterToCabinet/20250811/lerobot/data/chunk-000/"

    VIDEO_FOLDER = "./videos"
    os.makedirs(VIDEO_FOLDER, exist_ok=True)

    # -------------------------------------------
    # Loading dataset environment configuration
    # -------------------------------------------
    print("\n********** Loading dataset configuration\n")    
    DATASET_DIR = Path(DATASET_DIR)
    env_meta = get_env_metadata(DATASET_DIR)
    
    env_kwargs = env_meta["env_kwargs"]    
    layout_and_style_ids = env_kwargs.get("layout_and_style_ids")

    # -------------------------------------------
    # Environment definition
    # -------------------------------------------
    print("\n********** Building environment\n")

    # Environment instanciation
    env_cls = MyPnPCounterToCab    

    env = env_cls(
        robots = env_kwargs["robots"],
        layout_ids = None,
        style_ids = None,
        layout_and_style_ids=layout_and_style_ids,
        controller_configs = env_kwargs["controller_configs"],
        # Rest of the overrides
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        control_freq=20,
        horizon=500,
        camera_names=VIZ_CAMERAS,
        camera_heights=256,
        camera_widths=256,
    )  
    
    # Initialize robot models  
    obs = env.reset()  

    #print("\n********** Environment observation space\n")    
    #for key, val in obs.items():  
    #    print(f"{key}: shape={val.shape}, dtype={val.dtype}")

    # Keys used by the training data
    expert_keys = ["robot0_base_pos", "robot0_base_quat", "robot0_base_to_eef_pos", "robot0_base_to_eef_quat", "robot0_gripper_qpos"]

    # Wrappers
    env = GymWrapper(env, keys=expert_keys)  
    env = Float32Wrapper(env)

    # Second necessary reset
    obs = env.reset()

    # -------------------------------------------
    # Environment preparation
    # -------------------------------------------
    print("\n********** Environment preparation\n")

    # Select the dataset episode to evaluate on.  
    # Each episode corresponds to a specific kitchen layout, style, and object.  
    # ep_num = 8  → Apple  
    # ep_num = 27 → Orange  
    # ep_num = 4  → Carrot  
    ep_num = 4

    # Load the saved simulation data for the selected episode from disk.
    states   = get_episode_states(DATASET_DIR, ep_num)  
    xml      = get_episode_model_xml(DATASET_DIR, ep_num)  
    ep_meta  = get_episode_meta(DATASET_DIR, ep_num)  

    initial_state = {  
        "states":   states[0],  
        "model":    xml,  
        "ep_meta":  json.dumps(ep_meta),   # reset_to expects a JSON string  
    }     

    # Unwrap environment
    raw_env = env.unwrapped
       
    EXTRA_KEYS = ["obj_pos", "obj_quat", "obj_to_robot0_eef_pos", "obj_to_robot0_eef_quat"] 

    # -------------------------------------------
    # Eval pipeline
    # -------------------------------------------
    print("\n********** Neural network instanciation\n")    

    model = None
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset == "robot_only":
        print("\n---------- SimpleBC(input_dim=16, output_dim=12)\n")
        model = SimpleBC().to(DEVICE)

    elif args.dataset == "robot_w_obs":
        print("\n---------- SimpleBC2(input_dim=30, output_dim=12)\n")
        model = SimpleBC2().to(DEVICE)
    
    model.load_state_dict(torch.load(model_path))
    model.eval()

    print(f"\n**********Starting Evaluation on {DEVICE}...\n")

    obs = None 

    for ep in range(args.episodes):
        
        print(f"Starting Episode {ep}...")

        # Restore exact kitchen + object positions from the chosen dataset episode  
        reset_to(raw_env, initial_state)  

        raw_obs_dict = raw_env._get_observations(force_update=True)  

        if args.dataset == "robot_only":
            print("\n---------- robot_only")
            obs = np.concatenate(  
                [raw_obs_dict[k].flatten() for k in expert_keys]  
            ).astype(np.float32)

        elif args.dataset == "robot_w_obs":
            print("\n---------- robot_w_obs")
            obs = np.concatenate(  
            [raw_obs_dict[k].flatten() for k in expert_keys + EXTRA_KEYS]  
            ).astype(np.float32)   # now (30,)        

        frames = []
        
        for step in range(500):

            obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                # (12,) in LeRobot format
                action_lerobot = model(obs_t).cpu().numpy()[0]

            # Take step
            action_robosuite = lerobot_to_robosuite_action(action_lerobot)

            if args.dataset == "robot_only":    
                obs, reward, done, truncated, info = env.step(action_robosuite)

            elif args.dataset == "robot_w_obs":
                _, reward, done, truncated, info = env.step(action_robosuite)
                raw_obs_dict = raw_env._get_observations(force_update=True)   
                obs = np.concatenate(  
                    [raw_obs_dict[k].flatten() for k in expert_keys + EXTRA_KEYS]  
                ).astype(np.float32)
            
            # Render frame
            if step % 2 == 0:
                frames.append(render_tiled_frame(raw_env))

            if done or truncated:
                print(f"Episode {ep} finished at step {step}")
                break
        
        # Save Video
        if frames:
            vid_path = os.path.join(VIDEO_FOLDER, f"bc_ep_{ep}_{args.dataset}.mp4")
            imageio.mimsave(vid_path, frames, fps=20)
            print(f"SUCCESS: Episode {ep} saved to {vid_path}")

    env.close()

if __name__ == "__main__":
    main()