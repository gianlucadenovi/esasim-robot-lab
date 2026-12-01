# Robot replay to frames

A robot's recorded motion (MuJoCo qpos, esasim.robot-replay/1) as frames the 3D views play: a sample animation to ship with a robot.

Wire the robot's MJCF (and meshes), its view model (esasim.robot/1, .robot.json, as Robot Lab makes it) and a replay (esasim.robot-replay/1: qpos per frame at fps, as Robot Lab saves with a policy). It writes <name>.frames.json (the robot's position, orientation and joint angles at each frame, as the 3D scene view plays them back on its timeline) and a copy of the replay as <name>.replay.json, for MuJoCo users.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-robot-replay-to-frames` · version 2 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `model` Robot | Files (xml, stl, obj, json) | The MJCF, its meshes and its .robot.json view model Several connections. |
| `replay` Replay | Files (json) | esasim.robot-replay/1 Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `frames` Animation | Files (json) | <name>.frames.json and <name>.replay.json |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `name` Name | text | `"robot.walk"` | Files: <name>.frames.json, <name>.replay.json |
| `fps` Frames a second | number | `25` |  |
| `seconds` At most (seconds) | number | `20` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
