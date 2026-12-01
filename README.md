<!-- esasim: cover -->
![Robot Lab](assets/cover.jpg)
<!-- /esasim: cover -->

<div align="center">

<!-- Banner: upload a picture named banner.png under Data › Readme pictures (the dashboard with a robot in its scene works well), then: ![Robot Lab](pictures/banner.png) -->

# Robot Lab

**Describe a robot task once (the robot, its world, what it senses, what it controls, what counts as doing well) and train, test and reuse its policy on any machine: NVIDIA, AMD, Intel, Apple, Tenstorrent or plain CPUs.**

Robot Lab is EsaSim's framework for teaching robots by reinforcement learning. Everything about a task lives in one file, the robot task file, made of terms from a shared catalog; the Robot Lab blocks read it, train thousands of robots at once on the best backend each worker has, test the policy the same way every time, and keep it with a card that says exactly how to use it.

![type](https://img.shields.io/badge/type-Robotics-blue) ![language](https://img.shields.io/badge/language-Python-3776AB) ![runs on](https://img.shields.io/badge/runs%20on-NVIDIA%20%7C%20CPU-6f42c1) ![method](https://img.shields.io/badge/method-Reinforcement%20learning%20(PPO)-orange) ![physics](https://img.shields.io/badge/physics-MuJoCo%20%7C%20MuJoCo%20Warp-2b6cb0) ![status](https://img.shields.io/badge/status-in%20development%20(milestone%201%20of%205)-lightgrey) [![made with](https://img.shields.io/badge/made%20with-EsaSim-0b7285)](https://esacode.com/)

</div>

## Overview

Training a robot usually means one large program that mixes the robot, the world, the sensors, the rewards and the learning algorithm: nothing carries over to the next robot, and changing a reward means changing code. Robot Lab separates those pieces, following the structure NVIDIA Isaac Lab made the standard, and turns them into **settings instead of code**. Unlike Isaac Lab, it is not tied to one vendor's hardware: the same task, robot and policy run on every architecture EsaSim supports.

A task is made of terms, each a line in the task file with its settings:

| Part | What it says | Example |
|---|---|---|
| **Robot** | the robot's MuJoCo file, its base, its default pose | `unitree_g1.xml`, pelvis, `knees_bent` |
| **Scene** | the world around it | a flat floor, friction 0.8 |
| **Observations** | what the policy reads (and, separately, what the critic may know) | joint angles and speeds, gravity in the base's frame, the last action |
| **Actions** | what it controls | 29 joint position targets around the default pose, scale 0.5 |
| **Conditions** | named states other terms use | *standing*: pelvis above 0.65 m and torso upright |
| **Rewards** | weighted signals, summed every step | height × 3, upright × 2, pose × 2 *when standing*, action rate × −0.01 |
| **Terminations** | when an attempt ends | after 10 s |
| **Events** | what happens at startup, at reset, during an attempt | drop the robot to make lying poses; start from one, turned at random |
| **Curriculum** | what changes as the policy improves | an upward help on the torso, taken away as it succeeds |
| **Training** | the algorithm and its preset | PPO, preset *standup*, 4,096 robots, 90 minutes |

This project is where Robot Lab is built and tested. Once it passes its acceptance tests it becomes a public EsaSim template; the design is in the *Robot Lab design requirements* document.

## Flows

Run them in this order:

- **0 · Check the task**: reads a task file, builds its robot and scene, plays it a few seconds without a policy, and reports what the policy will read and do (joints, input sizes, reward terms) with the full term catalog. Run it after every change to a task file: it says what is wrong and how to fix it.
- **1 · Train**: trains the task with PPO on the best backend of the worker it lands on (MuJoCo Warp on an NVIDIA GPU, MuJoCo on the CPU otherwise), with live charts of the score, the success rate and every reward term. The policy goes to the project's `policies/` folder.
- **2 · Evaluate**: scores the policy on the task's own test: conditions it never trained on, no exploration noise, no help. The scores and the policy card go with it.

## The first task: the Unitree G1 stands up

`tasks/g1-standup.task.json` re-makes, as a task file, what the **Humanoid training** project's *Learn to stand up* flow does in code: robots lying where a fall left them learn to get up and stay up, with an upward help on the torso that is taken away as they succeed. Milestone 1 passes when Robot Lab reaches the same stand-up score (within 10 points) with no task-specific code.

| | |
|---|---|
| **Robot** | Unitree G1, 29 joints, 33 kg (collision shapes and motor gains of MuJoCo Playground) |
| **Policy reads** | 96 numbers: base speed and turn rate, gravity in the base's frame, joint angles and speeds, the last action (with sensor noise while learning) |
| **Critic reads** | 105 numbers: the same without noise, plus the pelvis height, the torso's lean, the feet's contacts, the base's speed in the world |
| **Success** | standing (pelvis above 0.65 m, torso within about 30° of upright) for the last 0.5 s of the attempt |
| **Score** | the success rate, less the share of help still given (100 % = always gets up, with no help) |

## Where it runs

| Worker | Physics | Learning |
|---|---|---|
| **NVIDIA GPU** | MuJoCo Warp: thousands of robots on the card | CUDA |
| **Any CPU** | MuJoCo, robots spread over every core (at most 512) | CPU |
| AMD, Apple, Intel GPU, Tenstorrent | *milestone 3: Robot Lab's PyTorch MuJoCo* | ROCm, MPS, XPU, Tenstorrent |

The physics backend and the learning device are chosen by each worker at run time; the task file never names hardware.

## What you need

- A machine with the EsaSim worker (Project › Compute); an NVIDIA GPU to train in reasonable time.
- Python packages, installed by the worker the first time: `torch`, `mujoco`, `onnx`, and on NVIDIA machines `mujoco-warp` and `warp-lang`. Nothing else is downloaded and no account or key is needed.

## How to run it

1. Under **Compute**, check that a worker is available for this project (an NVIDIA one for training).
2. Run **0 · Check the task** and read its report under **Results**.
3. Run **1 · Train**. **Finish now** ends it early and still keeps the best policy.
4. Run **2 · Evaluate** to score the policy on the task's own test.

## Settings worth knowing

- **All flows**: **Task**, the task file to use (empty: the only one wired in).
- **Train**: **Minutes**, **Robots learning at once** (empty: 4,096 on a GPU, 256 on a CPU), **Backend** (Auto, NVIDIA, CPU), **Seed**, **Training** (Continue from the policy wired in, or Start over).
- **Evaluate**: **Attempts** (200), **Seed** (held out from training), **With the training help** (off: the true score).
- In a task file: every term, its settings, their units and defaults are listed in `term_catalog.json` (written by **0 · Check the task**).

## What you get

- `policy.pt` (to continue training), `policy.onnx` (to run the policy anywhere: ONNX Runtime on CPU, CUDA, ROCm, Core ML, OpenVINO; input normalization built in), `card.json` and `README.md` (the policy card: its robot, its inputs in order, its outputs, its task and its scores).
- `training.csv`: the learning curve, one row every few seconds, with every reward term.
- `scores.json`: the evaluation (success rate, time to succeed, return, why attempts failed, each reward term).
- `task_report.json` / `.md` and `term_catalog.json`: what a task builds and every term available.

## Data and licences

- No dataset is read: every step is simulated.
- Unitree G1 physics model: MuJoCo Menagerie (Unitree Robotics, BSD-3-Clause), with the collision set and actuator gains of MuJoCo Playground (Apache 2.0), both by Google DeepMind. MuJoCo and MuJoCo Warp by Google DeepMind (Apache 2.0).
- The simulation and PPO code started from the **Humanoid training** project's.
- NVIDIA Isaac Sim assets, once imported (milestone 4), stay under NVIDIA's licence: import them into your own project; the template never ships them.
- The code of the blocks and of `lib/` is EsaSim's.

## Notes

- **Milestones**: 1, core on one robot (now); 2, the dashboard and the curriculum runner; 3, every architecture (PyTorch MuJoCo for AMD, Apple, Intel and Tenstorrent); 4, NVIDIA (OpenUSD) assets, the full sensor library, learning from demonstrations; 5, documentation and publishing the template.
- The library lives in the project's assets (`lib/`) while Robot Lab is being built, so it can be changed and versioned with the project; the published template will ship it as a package.
- The robot file here has collision shapes only (no visual meshes): enough for training; the 3D view of a trained policy comes with the Play block.

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Robotics & manipulation).

### Blueprints in this repository

- [G1 · 0 · Setup](blueprints/g1-0-setup.json) · 4 blocks · version 23
- [G1 · 5 · Evaluate](blueprints/g1-5-evaluate.json) · 6 blocks · version 1
- [G1 · Directions test](blueprints/g1-directions-test.json) · 3 blocks · version 8
- [G1 · Fetch meshes](blueprints/g1-fetch-meshes.json) · 1 block · version 1
- [G1 · Market cover](blueprints/g1-market-cover.json) · 5 blocks · version 3
- [G1 · Train on the RTX 3070](blueprints/g1-train-on-the-rtx-3070.json) · 4 blocks · version 1

### Workspace blocks it uses

- [Robot Lab · Setup](blocks/ws-robot-lab-setup) · version 18
- [Robot Lab · Dashboard](blocks/ws-robot-lab-dashboard) · version 30
- [Robot Lab · Evaluate](blocks/ws-robot-lab-evaluate) · version 6
- [Fetch files from the web](blocks/ws-fetch-files-from-the-web) · version 1
- [MuJoCo model to GLB](blocks/ws-mujoco-model-to-glb) · version 3
- [Robot replay to frames](blocks/ws-robot-replay-to-frames) · version 2

### Assets

The files the project's views draw with (3D models, textures, sounds), in [assets/](assets/):

- [armchair_413536033.glb](assets/armchair_413536033.glb) · 3.9 KB
- [armchair_413536033.prop.json](assets/armchair_413536033.prop.json) · 2.2 KB
- [armchair_413536033.webp](assets/armchair_413536033.webp) · 44 KB
- [armchair_413536033.xml](assets/armchair_413536033.xml) · 1.0 KB
- [balance-beam_413536033.glb](assets/balance-beam_413536033.glb) · 4.7 KB
- [balance-beam_413536033.prop.json](assets/balance-beam_413536033.prop.json) · 2.2 KB
- [balance-beam_413536033.webp](assets/balance-beam_413536033.webp) · 54 KB
- [balance-beam_413536033.xml](assets/balance-beam_413536033.xml) · 1017 B
- [barrel-drum_413536033.glb](assets/barrel-drum_413536033.glb) · 19 KB
- [barrel-drum_413536033.prop.json](assets/barrel-drum_413536033.prop.json) · 1.3 KB
- [barrel-drum_413536033.webp](assets/barrel-drum_413536033.webp) · 46 KB
- [barrel-drum_413536033.xml](assets/barrel-drum_413536033.xml) · 522 B
- [bench-park_413536033.glb](assets/bench-park_413536033.glb) · 4.1 KB
- [bench-park_413536033.prop.json](assets/bench-park_413536033.prop.json) · 1.9 KB
- [bench-park_413536033.webp](assets/bench-park_413536033.webp) · 43 KB
- [bench-park_413536033.xml](assets/bench-park_413536033.xml) · 820 B
- [block-obstacle-30-cm_413536033.glb](assets/block-obstacle-30-cm_413536033.glb) · 1.8 KB
- [block-obstacle-30-cm_413536033.prop.json](assets/block-obstacle-30-cm_413536033.prop.json) · 1.4 KB
- [block-obstacle-30-cm_413536033.webp](assets/block-obstacle-30-cm_413536033.webp) · 21 KB
- [block-obstacle-30-cm_413536033.xml](assets/block-obstacle-30-cm_413536033.xml) · 511 B
- [bollard_413536033.glb](assets/bollard_413536033.glb) · 11 KB
- [bollard_413536033.prop.json](assets/bollard_413536033.prop.json) · 1.3 KB
- [bollard_413536033.webp](assets/bollard_413536033.webp) · 54 KB
- [bollard_413536033.xml](assets/bollard_413536033.xml) · 448 B
- [box-cardboard-30_413536033.glb](assets/box-cardboard-30_413536033.glb) · 3.4 KB
- [box-cardboard-30_413536033.prop.json](assets/box-cardboard-30_413536033.prop.json) · 1.3 KB
- [box-cardboard-30_413536033.webp](assets/box-cardboard-30_413536033.webp) · 24 KB
- [box-cardboard-30_413536033.xml](assets/box-cardboard-30_413536033.xml) · 553 B
- [box-cardboard-50_413536033.glb](assets/box-cardboard-50_413536033.glb) · 3.3 KB
- [box-cardboard-50_413536033.prop.json](assets/box-cardboard-50_413536033.prop.json) · 1.4 KB
- [box-cardboard-50_413536033.webp](assets/box-cardboard-50_413536033.webp) · 26 KB
- [box-cardboard-50_413536033.xml](assets/box-cardboard-50_413536033.xml) · 566 B
- [bucket_413536033.glb](assets/bucket_413536033.glb) · 11 KB
- [bucket_413536033.prop.json](assets/bucket_413536033.prop.json) · 1.6 KB
- [bucket_413536033.webp](assets/bucket_413536033.webp) · 25 KB
- [bucket_413536033.xml](assets/bucket_413536033.xml) · 681 B
- [cabinet-drawers_413536033.glb](assets/cabinet-drawers_413536033.glb) · 9.2 KB
- [cabinet-drawers_413536033.prop.json](assets/cabinet-drawers_413536033.prop.json) · 1.4 KB
- [cabinet-drawers_413536033.webp](assets/cabinet-drawers_413536033.webp) · 48 KB
- [cabinet-drawers_413536033.xml](assets/cabinet-drawers_413536033.xml) · 550 B
- [chair-office_413536033.glb](assets/chair-office_413536033.glb) · 35 KB
- [chair-office_413536033.prop.json](assets/chair-office_413536033.prop.json) · 5.0 KB
- [chair-office_413536033.webp](assets/chair-office_413536033.webp) · 54 KB
- [chair-office_413536033.xml](assets/chair-office_413536033.xml) · 2.8 KB
- [chair-wood_413536033.glb](assets/chair-wood_413536033.glb) · 6.7 KB
- [chair-wood_413536033.prop.json](assets/chair-wood_413536033.prop.json) · 3.3 KB
- [chair-wood_413536033.webp](assets/chair-wood_413536033.webp) · 54 KB
- [chair-wood_413536033.xml](assets/chair-wood_413536033.xml) · 1.8 KB
- [cinder-blocks-row_413536033.glb](assets/cinder-blocks-row_413536033.glb) · 4.6 KB
- [cinder-blocks-row_413536033.prop.json](assets/cinder-blocks-row_413536033.prop.json) · 2.7 KB
- [cinder-blocks-row_413536033.webp](assets/cinder-blocks-row_413536033.webp) · 40 KB
- [cinder-blocks-row_413536033.xml](assets/cinder-blocks-row_413536033.xml) · 1.3 KB
- [covers/b85c921c-8c6e-417e-98d0-78464cdb7299.webp](assets/covers/b85c921c-8c6e-417e-98d0-78464cdb7299.webp) · 185 KB
- [crate-plastic_413536033.glb](assets/crate-plastic_413536033.glb) · 4.6 KB
- [crate-plastic_413536033.prop.json](assets/crate-plastic_413536033.prop.json) · 2.5 KB
- [crate-plastic_413536033.webp](assets/crate-plastic_413536033.webp) · 27 KB
- [crate-plastic_413536033.xml](assets/crate-plastic_413536033.xml) · 1.2 KB
- [desk-office_413536033.glb](assets/desk-office_413536033.glb) · 7.8 KB
- [desk-office_413536033.prop.json](assets/desk-office_413536033.prop.json) · 2.2 KB
- [desk-office_413536033.webp](assets/desk-office_413536033.webp) · 45 KB
- and 486 more

Keys pasted in blocks (secret settings) are not saved here, nor are the team and the results of runs.
