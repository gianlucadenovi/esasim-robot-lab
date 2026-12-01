# Robot Lab · Setup

What the Robot Lab dashboard's buttons do: check the robot and the scenarios, save the ones edited and the robot profile, import a robot from NVIDIA's catalog, train the scenarios in order, or drive o

Wire the Robot Lab library (lib/*.py) and the project folder's files (such as h1/tasks/*.task.json, h1/robots/*/*, h1/actuators/*.actuator.json, h1/models/*, h1/policies/*/*.policy.pt) to Files, and keep Out in that folder (h1): it writes tasks/, robots/<robot>/, actuators/, view/, policies/<scenario>/, tests/ and status/ there. Scenarios take what they leave out from the robot profile (robots/<robot>/<robot>.profile.json): motors (actuators/<id>.actuator.json), default pose, observations through the robot's sensors (their noise, latency and rate), and the @feet, @torso, @group:<name> values. The Dashboard view sets Action and the rest for each run; by hand, Check is the default. Adopt copies the scenarios, robot files and policies wired in (one Project assets block per policy folder) into the folder. Train: the scenarios named in Train, in order; the first continues from the policy of the scenario named in After (or its own, when Start is Continue). Drive: one robot with the policy of Drive policy in the world of Place (on Ground, at Difficulty), driven by hand from the dashboard's Test tab, in real time, for Drive minutes; every drive is recorded (tests/drives/). Simulator truth: what to do when a policy reads exact values a real robot cannot know (warn, strict: refuse, off). Backend Auto runs on any worker, NVIDIA on a GPU worker. Live: the robots on channel robots, training rows (with the scenario) on train, a drive on drive, a caption on status.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-robot-lab-setup` · version 18 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files (py, xml, json, obj, stl, pt, onnx, md, csv, usd, usda, usdc, usdz, zip) | The Robot Lab library, the scenarios, the robot and its profile, its motors, the scenes' models, the policies Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `out` Project folder | Files (json, xml, obj, ply, pt, onnx, csv, md) | tasks/, robots/<robot>/, actuators/, view/, policies/<scenario>/, tests/, status/: keep it in the project's folder |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `action` Action | select | `"Check"` | Adopt: copy the scenarios, robot files and policies wired in into this block's folders (to start a folder from older files). Drive: one robot driven by hand from the dashboard's Test tab |
| `scenarios` Scenarios, in order | text | `""` | Their names, separated by commas (the dashboard fills it) |
| `edits` Edits | textarea | `""` | Save: the scenarios to write, as JSON {name: task}; __profile__: {path, profile} writes the robot profile; __actuators__: {path: motor} writes motor files |
| `train` Train | text | `""` | Train: the scenarios to train, in order |
| `after` After | text | `""` | Train: the scenario whose policy the first one continues from |
| `start` Start | select | `"Continue"` |  |
| `minutes` Minutes each | number | `0` | 0: each scenario's own training time |
| `backend` Backend | select | `"Auto"` |  |
| `sensors` Simulator truth in the policy | select | `"warn"` | warn: note it; strict: refuse the scenario; off: allow it |
| `source` Import: source | text | `""` | A path of Isaac Sim's catalog (Robots/Unitree/H1/h1.usd), a URL, or a USD file or zip in the assets |
| `name` Import: name | text | `""` |  |
| `show` Robots in the views | number | `3` |  |
| `drive_policy` Drive: policy | text | `""` | The scenario whose trained policy drives the robot |
| `place` Drive: place | text | `""` | The scenario whose world it walks in (empty: the policy's own) |
| `ground` Drive: ground | text | `""` | On a terrain: the kind of ground it starts on (stairs_up, slope_down…) |
| `difficulty` Drive: difficulty | select | `"medium"` |  |
| `speed` Drive: top speed | number | `0.8` | m/s at full forward |
| `drive_minutes` Drive: minutes | number | `15` | The session ends after this long (or when you end it) |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
