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

---

## Instruction afin de lancer la pipeline de Behavioral Cloning

Le dataset utilisé corrresponde aux donnés cible fait par des humains pour une tâche atomique de type ⁠ PickPlaceCounterToCabinet ⁠.
Le dataset utilisé peut être téléchargé avec la comande suivante :

⁠> python -m robocasa.scripts.download_datasets --tasks PickPlaceCounterToCabinet ⁠

Pour plus d'information sur le dataset : [RoBo CASA Dataset](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html)
Il est fondamental d'avoir ces données avant de lancer les scripts di-dessous.

### Entraînement ⁠ train_bc.py ⁠

La version actuelle du code implémente une validation croissée:

- 80% des données pour le l'entraînement
- 20% des données pour la validation

Deux scénarios d'entraînement sont possibles:

-⁠ ` robot_only` ⁠: permet d'entraîner le MLP en utilisant que les données proprioceptives du robot (on parle ici d'un vecteur de 16 dimensions).
La ligne de commande ci-dessous permet de lancer ce scenario

> uv run --with "numpy==2.2.5" python train_bc.py --dataset "robot_only" ⁠

- ⁠` robot_w_obs`: permet d'entraîner le MLP en utilisant que les données proprioceptives + l'état des objets : 16 dimensions (robot) + 14 dimensions pour l'état des objets. La ligne de commande ci-dessous permet de lancer ce scenario

> uv run --with "numpy==2.2.5" python train_bc.py --dataset "robot_w_obs" ⁠

### Utilisation du model

Les deux scénarios évoqués ci-dessus peuvent être lancés via les commandes suivantes pour ⁠ robot_only ⁠ et ` robot_w_obs` respectivement.

> uv run --with "numpy==2.2.5" python eval_bc.py --dataset "robot_only" --episodes 2 ⁠
> uv run --with "numpy==2.2.5" python eval_bc.py --dataset "robot_only" --episodes 2 ⁠

La gestion des repertoires pour les points suivants foit se faire directement ddans les scripts:

#### train_bc.py

- DATASET_DIR ⁠ : repertoire du dataset.
- DATASET_PATH ⁠ : repertoire qui pointe é l'endroit o`u les fichiers episode_*.parquet sont gardés.
- MODEL_SAVE_PATH ⁠ : repertoire de sortie + nom du fichier du modèle entraîné.

#### eval_bc.py

-  ⁠⁠DATASET_DIR ⁠ : repertoire du dataset
-  ⁠⁠model_path ⁠ : chemin du fichier ⁠ *.pth ⁠ à charger lors du lancement.
-  VIDEO_FOLDER ⁠ : chemain de sortie des vidéos générés.
