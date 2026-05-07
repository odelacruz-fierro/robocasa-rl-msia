# Standard library imports
import glob
import json
import os
import sys
import argparse
from pathlib import Path


# Third-party imports
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import robosuite
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt

# RoboCasa imports
from robocasa.scripts.dataset_scripts.playback_dataset import reset_to 

from robocasa.utils.lerobot_utils import ( 
    get_env_metadata,
    get_episode_states,
    get_episode_model_xml,
    get_episode_meta  
)

# Add parent directory to path to import env module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Custom imports
from env import SimpleBC, SimpleBC2
from env import load_expert_data, load_expert_data_with_obj


def main():
    # -------------------------------------------
    # Command line interface
    # -------------------------------------------
    parser = argparse.ArgumentParser(description="MLP Behavioral Cloning - Training pipeline")
    
    # Select training dataset
    # robot_only: 16-dim proprioceptive observation (no object state)  
    # robot_w_obs: 30-dim observation (16 proprio + 14 object state)
    parser.add_argument("--dataset", type=str, default="robot_only")

    args = parser.parse_args()       
    
    # -------------------------------------------------
    # /!\ Please adapt the paths below according
    # to your own installation folder architecture.
    # -------------------------------------------------
    # Dataset
    DATASET_DIR = "external/robocasa/datasets/v1.0/target/atomic/PickPlaceCounterToCabinet/20250811/lerobot"

    # Directory containing episode_*.parquet files
    DATASET_PATH = "external/robocasa/datasets/v1.0/target/atomic/PickPlaceCounterToCabinet/20250811/lerobot/data/chunk-000/"   

    # -------------------------------------------
    # Output path
    # -------------------------------------------
    # Path where the trained BC model weights will be saved
    if args.dataset == "robot_only":
        MODEL_SAVE_PATH = f"./models/bc_model_{args.dataset}.pth"

    elif args.dataset == "robot_w_obs":
        MODEL_SAVE_PATH = f"./models/bc_model_{args.dataset}.pth"

    # -------------------------------------------
    # # Load environment configuration
    # from extras/dataset_meta.json
    # -------------------------------------------
    # This contains the exact env_kwargs used during data collection 
    env_meta = get_env_metadata(Path(DATASET_DIR))

    # Extract and override specific kwargs for headless data collection
    env_kwargs = env_meta["env_kwargs"]  
    env_kwargs["env_name"] = env_meta["env_name"]
    env_kwargs["has_renderer"] = False                  # No 3D window (headless)
    env_kwargs["has_offscreen_renderer"] = False        # No GPU framebuffer (not needed for state replay)
    env_kwargs["use_camera_obs"] = False                # Skip image observations (only need proprioception + object state)
    
    # Instantiate the PickPlaceCounterToCabinet environment
    raw_env = robosuite.make(**env_kwargs)

    # Initialize robot models
    raw_env.reset()

    # -------------------------------------------
    # Dataset loading
    # -------------------------------------------
    if args.dataset == "robot_only":
        print("\n********** load_expert_data(...)\n")
        obs_tensor, action_tensor = load_expert_data(DATASET_PATH)

    elif args.dataset == "robot_w_obs":
        print("\n********** load_expert_data_with_obj(...)\n")
        obs_tensor, action_tensor = load_expert_data_with_obj(DATASET_DIR, raw_env, num_episodes=500)

    # Release the MuJoCo simulator — raw_env is no longer needed after data collection  
    raw_env.close()

    # -------------------------------------------
    # Neural network (MLP)
    # -------------------------------------------
    dataset = TensorDataset(obs_tensor, action_tensor)

    n_total = len(dataset)  
    n_val   = int(0.2 * n_total)  
    n_train = n_total - n_val

    train_set, val_set = random_split(dataset, [n_train, n_val])

    #train_loader = DataLoader(dataset, batch_size=256, shuffle=True)
    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=256, shuffle=False)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset == "robot_only":
        # 16-dim (robot observation space) + 12-dim (actions)
        print("\n********** SimpleBC(input_dim=16, output_dim=12)\n")
        model = SimpleBC(input_dim=16, output_dim=12).to(DEVICE)  

    elif args.dataset == "robot_w_obs":
        # 30-dim (robot + objects observation space) + 12-dim (actions)
        print("\n********** SimpleBC2(input_dim=30, output_dim=12)\n")
        model = SimpleBC2(input_dim=30, output_dim=12).to(DEVICE) 
    
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()  
    
    print(f"Training on {DEVICE}...\n")
    
    # Training Loop
    epochs = 100

    # Initialize storage
    loss_history_train = []
    loss_history_val = []

    for epoch in range(epochs):
        
        # --- Training --- 
        model.train()
        train_loss = 0

        for batch_obs, batch_act in train_loader:  
            batch_obs, batch_act = batch_obs.to(DEVICE), batch_act.to(DEVICE)

            optimizer.zero_grad()  
            preds = model(batch_obs)  
            loss = criterion(preds, batch_act)  
            loss.backward()  
            optimizer.step()

            train_loss += loss.item()

        # Compute batch training loss
        avg_loss_train = train_loss / len(train_loader)
        loss_history_train.append(avg_loss_train)

        # --- Validation ---
        model.eval()  
        val_loss = 0

        with torch.no_grad():  
            for batch_obs, batch_act in val_loader:  
                batch_obs, batch_act = batch_obs.to(DEVICE), batch_act.to(DEVICE)  
                val_loss += criterion(model(batch_obs), batch_act).item()
        
        # Compute batch training loss
        avg_loss_val = val_loss / len(val_loader)
        loss_history_val.append(avg_loss_val)


        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Train MSE: {train_loss/len(train_loader):.6f} | Val MSE: {val_loss/len(val_loader):.6f}")      
  
    torch.save(model.state_dict(), MODEL_SAVE_PATH)  
    print(f"Model saved to {MODEL_SAVE_PATH}")

    # Style
    plt.style.use('seaborn-v0_8-muted') 

    plt.figure(figsize=(10, 5), dpi=100)
    plt.plot(loss_history_train, label='Training Loss', color='#2A9D8F', linewidth=2.5)
    plt.plot(loss_history_val, label='Validation Loss', color='#E76F51', linewidth=2.5, linestyle='--')

    # Grid transparency
    plt.grid(True, linestyle = '--', alpha=0.6)

    # Remove the top and right spines
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

    # Legends
    plt.xlabel('Epoch', fontweight='bold')
    plt.ylabel('MSE Loss', fontweight='bold')
    plt.title(f'Behavior Cloning Training Progress - {args.dataset}', fontsize=14, pad=15)
    plt.legend(frameon=False)

    plt.tight_layout() # Prevents label clipping

    plt.savefig(
        f'./images/loss_plot_{args.dataset}.png',
        dpi=300,               # High resolution (standard for docs/reports)
        bbox_inches='tight',   # CRITICAL: Automatically adjusts margins so nothing is cut off
        facecolor='white'      # Ensures background isn't transparent (can be annoying in some viewers)
    )

    plt.show()

if __name__ == "__main__":
    main()