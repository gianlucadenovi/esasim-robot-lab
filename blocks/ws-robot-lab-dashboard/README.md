# Robot Lab · Dashboard

A robot project in three tabs and a training dialog: the robot (profile, joints and motors, sensors wired to what the policy reads, 3D view of where they sit, JSON editor), the scenarios each on its o

Put it in a flow with a Robot Lab · Setup block (node id in Block it drives, default setup) whose output is kept in the project folder named in Folder (such as h1), and wire Setup's live telemetry into it. It reads the robot profile (Folder/robots/<robot>/<robot>.profile.json), the robot's 3D model (Folder/view/<robot>.robot.json), the scenarios (Folder/tasks/*.task.json), the policies' cards and the last check (Folder/status/). Robot: what the robot is, its body, joint groups and motors; its sensors wired to what the policy and the critic read, with a warning when the policy reads simulator truth; a 3D view of where each sensor sits and what it sees; the profile as JSON. Scenarios: each one's goal, commands, world (ground, materials, objects, lights, sounds), rewards, pushes and starts, training and JSON. Settings: choices for the whole project. Training (header button): pick the scenarios and their order, start, and watch the one learning. Save writes the scenarios and the profile changed; Check checks them all. Order: the scenarios' order, names separated by commas.

An [EsaSim](https://esacode.com/) blueprint block: a view that draws in the browser, in JavaScript (`frontend.js`, `function render(ctx)`).

| | |
|---|---|
| Block | `ws-robot-lab-dashboard` · version 30 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |

## Inputs

| Port | Type | Description |
|---|---|---|
| `data` Live | Stream | The Setup block's live telemetry: training rows and captions Several connections. Optional. |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `folder` Folder | text | `"h1"` | The project folder the Setup block keeps its output in |
| `order` Order | text | `""` | The scenarios in training order, separated by commas |
| `to` Block it drives | text | `"setup"` | The node id of the Setup block |
| `backend` Train on | select | `"NVIDIA"` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
