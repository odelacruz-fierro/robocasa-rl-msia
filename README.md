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

#### Composite Tasks (not implemented)
Combination of multiple atomic tasks into longer sequences.

---

### 🧠 Methods

We explore the following approaches:

- Reward shaping
- Curriculum learning
- Imitation learning + Reinforcement learning hybrid

---

## Robot Training

### First option : with reward only

Training script is in the folder rl_scripts and allows to train models for three different configurations
- (1) PressButton task
- (2) Pick & Place task with reward shaping
- (3) Pick & Place task with curriculum learning

**Arguments**
- --n_envs, "Number of parallel environments"
- --task, "Task name" ((1) - "MicrowavePressButton", (2) - "PnPCounterToBowl", (3) - "PnPBowl")
- --headless, "Run without renderer", True by default
- --seed, "Random seed"
- --steps, "Number of training steps"
- --device, "Device for training"

**Examples**
- (1) Press Button
  > python train_robocasa.py --task "MicrowavePressButton" --steps 1_000_000 --device "cuda"
- (2) Pick & Place (Reward shaping)
  > python train_robocasa.py --task "PnPCounterToBowl" --steps 2_000_000 --device "cuda"
- (3) Pick & Place (Curriculum)
  > python train_robocasa.py --task "PnPBowl" --steps 3_000_000 --device "cuda"


