# RoboCasa RL – MSIA Project

Reinforcement Learning project for robotic manipulation tasks using the **RoboCasa** environment.

---

## 📌 Project Overview

This project focuses on training a robot to perform manipulation tasks in simulated kitchen environments using **reinforcement learning (RL)**.

RoboCasa provides:
- Diverse indoor scenes (kitchens, appliances, objects)
- Rich object interactions
- Long-horizon manipulation tasks
- Benchmark datasets and trajectories

---

### 🎯 Objective

The goal is to:

> Train the **Panda Omron robot** to solve an **atomic task** in RoboCasa  
> (excluding navigation).

---

### 🧩 Tasks

#### Atomic Tasks (selected)

- Pick & place
- Press button

---

### 🧠 Methods

We explore the following approaches:

- Reward shaping
- Curriculum learning
- Imitation learning : Behavioral cloning
---

### Requirements

Robocasa and Robosuite are mandatory. They have to be installed from repository cloning.
The environment needs the following additional packages to work:

```
- gymnasium==0.29.1
- imageio==2.37.3
- lerobot==0.3.3
- matplotlib==3.10.8
- numpy==2.2.5
- pandas==3.0.1
- sb3-contrib==2.8.0
- stable-baselines3==2.7.1
- torch==2.7.1
```

Gymnasium may be incompatible with stable-baselines3 at installation. In that case, please install `gymanasium==1.2.0` without lerobot. Installing lerobot will then downgrade gymnasium to the right version for Robocasa.

---

## Robot Training (Reward shaping, Curriculum learning)


Training script is in the folder rl_scripts and allows to train models for three different configurations
- (1) PressButton task
- (2) Pick & Place task with reward shaping
- (3) Pick & Place task with curriculum learning

**Arguments**
- `--n_envs`, "Number of parallel environments"
- `--task` "Task name"
  - (1) "MicrowavePressButton"
  - (2) - "PnPCounterToBowl"
  - (3) - "PnPBowl"
- `--headless`, "Run without renderer", True by default
- `--seed`, "Random seed"
- `--steps`, "Number of training steps"
- `--device`, "Device for training"

**Examples**
- (1) Press Button
```
python train_robocasa.py --task "MicrowavePressButton" --steps 1_000_000 --device "cuda"
```
- (2) Pick & Place (Reward shaping)
```
python train_robocasa.py --task "PnPCounterToBowl" --steps 2_000_000 --device "cuda"
```
- (3) Pick & Place (Curriculum)
```
python train_robocasa.py --task "PnPBowl" --steps 3_000_000 --device "cuda"
```

---
## Robot Evaluation

Similarly to training, an evaluation script is available in the folder `rl_scripts`

**Arguments**
- `--task` "Task name"
  - (1) "MicrowavePressButton"
  - (2) - "PnPCounterToBowl"
  - (3) - "PnPBowl"
- `--model_path` "Path to trained model" (mandatory, without zip extension)
- `--seed`, "Random seed"
- `--episodes`,
- `--save_video`, "Save video of evaluation"
- `--video_path`, "Directory to save videos"

**Examples**
- (1) Press Button
```
python eval_robocasa.py --task "MicrowavePressButton" --model_path ../models/model_pressButton --save_video --video_path ../eval_videos
```
- (2) Pick & Place (Reward shaping)
```
python eval_robocasa.py --task "PnPCounterToBowl" --model_path ../models/model_PnPBowl_RS --save_video --video_path ../eval_videos
```

- (3) Pick & Place (Curriculum)
```
python eval_robocasa.py --task "PnPBowl" --model_path ../models/model_PnPBowl_CL --save_video --video_path ../eval_videos
```

---

## Imitation learning : Behavioral cloning

### Dataset installation

The dataset used contains examples done by a human operator for an atomic task of type "PickPlaceCounterToCabinet". The dataset can be downloaded with the following command :

⁠  > python -m robocasa.scripts.download_datasets --tasks PickPlaceCounterToCabinet ⁠

For more information on the dataset [RoBo CASA Dataset](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html).
It is mandatory to download data before executing training and execution scripts located in rl_scripts folder.

### Training

Current version of code implements a cross validation:

- 80% for training data
- 20% for validation data

Deux training scenarios are possible:

- ⁠`robot_only`: to train MLP using only proprioceptive data of the robot (vector of size 16), launched by the following command line:

```
uv run --with "numpy==2.2.5" python train_bc.py --dataset "robot_only" ⁠
```

- ⁠`robot_w_obs`: to train MLP using proprioceptive data of the robot and objects state (vector of size 16 for the robot and 14 for objects state), launched by the following command line:

```
uv run --with "numpy==2.2.5" python train_bc.py --dataset "robot_w_obs" ⁠
```

### Model usage

Both scenarios can be launched through commmand line interface:

```
uv run --with "numpy==2.2.5" python eval_bc.py --dataset "robot_only" --episodes 2
```
```
uv run --with "numpy==2.2.5" python eval_bc.py --dataset "robot_only" --episodes 2 ⁠
```

Example is given with "robot_only", it is sufficient to replace by "robot_w_obs" for the second scenario

Data directory has to be managed directly in the scripts (search for line where each variable is defined):

#### train_bc.py

- `DATASET_DIR` ⁠ : dataset directory
- `DATASET_PATH` ⁠ : dataset pointing where files episode_*.parquet are stored
- `MODEL_SAVE_PATH` ⁠ : output directory + trained model filename

#### eval_bc.py

- `⁠⁠DATASET_DIR` ⁠ : dataset directory
- `⁠⁠model_path` ⁠ : path to file ⁠ `*.pth` ⁠to load for evaluation.
- `VIDEO_FOLDER` ⁠ : output path of generated videos.
