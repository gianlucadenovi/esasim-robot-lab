<!-- esasim: cover -->
![Robot Lab](assets/cover.svg)
<!-- /esasim: cover -->

# Robot Lab

Robot Lab takes a robot from its description to a trained, tested and reusable policy. Everything about a task lives in one file, the **robot task file** (`tasks/<name>.task.json`), edited from the dashboard or by an AI agent; EsaSim's Robot Lab blocks read it, train on any worker and keep each policy with its card.

> **In development.** This project is where Robot Lab is built and tested. When it passes its acceptance tests it becomes a public EsaSim template.

## How it works

1. **Robot and world**: a robot (MJCF, URDF, or OpenUSD from the NVIDIA ecosystem) and its scene, from the project's assets.
2. **The task**: sensors on the robot's links, what the policy observes and controls, weighted reward terms, when an attempt ends, what is randomized, and the curriculum of training stages.
3. **Train**: each stage runs as an ordinary EsaSim run on the best worker available; the physics backend and the learner device are chosen per worker.
4. **Test and reuse**: a fixed evaluation scores every policy; the policy is kept as ONNX and PyTorch files with a card that describes its inputs and outputs.

## Milestones

1. Core on one robot (Spot learning to stand and self-right): task file, Robot task, Train, Evaluate and Play blocks.
2. Dashboard and curriculum runner.
3. Every architecture: our PyTorch MuJoCo fork for AMD, Apple, Intel and Tenstorrent.
4. NVIDIA (USD) assets, the full sensor library, learning from demonstrations.
5. Documentation and publishing the template.

<!-- esasim: files of the project -->

---

An [EsaSim](https://esacode.com/) project of the workspace Gianluca De Novi's workspace (Robotics & manipulation).

### Blueprints in this repository

None yet.

Keys pasted in blocks (secret settings) are not saved here. Datasets, results and the team stay in EsaSim.
