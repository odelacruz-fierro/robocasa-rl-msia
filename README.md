# RoboCasa RL – MSIA Project

Reinforcement Learning project for robotic manipulation tasks using the **RoboCasa** environment.

---

## 📌 Overview

This project focuses on training a robot to perform manipulation tasks in simulated kitchen environments using **reinforcement learning (RL)**.

RoboCasa provides:
- Diverse indoor scenes (kitchens, appliances, objects)
- Rich object interactions
- Long-horizon manipulation tasks
- Benchmark datasets and trajectories :contentReference[oaicite:1]{index=1}

---

## 🎯 Objective

The goal is to:

> Train the **Panda Omron robot** to solve an **atomic task** in RoboCasa  
> (excluding navigation). :contentReference[oaicite:2]{index=2}

---

## 🧩 Tasks

### Atomic Tasks
- Open / close door
- Open / close lid
- Pick & place
- Insert object
- Press button
- Turn knob / lever
- Slide rack :contentReference[oaicite:3]{index=3}

### Composite Tasks
Combination of multiple atomic tasks into longer sequences.

---

## 🧠 Methods

We explore the following approaches:

- Reward shaping
- Curriculum learning
- Imitation learning + Reinforcement learning hybrid :contentReference[oaicite:4]{index=4}