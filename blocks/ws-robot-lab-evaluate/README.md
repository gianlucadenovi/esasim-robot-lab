# Robot Lab · Evaluate

Scores a Robot Lab policy on its task's own test: held-out seeds, no exploration or sensor noise, no curriculum help; the first attempts play live in 3D, in real time; writes the scores and the policy

Wire the same Project assets as Train to Files and a policy.pt to Policy. The scores: success rate, time to succeed, mean return, why attempts failed, and each reward term's mean. The same test on every machine, so scores compare across versions, projects and architectures. Live: the first attempt of the robots shown, in real time (channel robots), and a caption (channel status).

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-robot-lab-evaluate` · version 6 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker, NVIDIA GPU |

## Inputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files (py, xml, json, stl, obj, png) | The Robot Lab library, the robot and the task files Several connections. |
| `policy` Policy | Files (pt) | The Robot Lab policy (policy.pt) to score |

## Outputs

| Port | Type | Description |
|---|---|---|
| `scores` Scores | Metrics (json) | scores.json |
| `card` Policy card | Files (json, md) | card.json and README.md with these scores |
| `view` 3D view files | Files (json) | <robot>.robot.json and <task>.scene.json |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `task` Task | text | `""` | The task file (such as g1-standup); empty: the only one wired in |
| `episodes` Attempts | number | `200` |  |
| `seed` Seed | number | `1000` | Keep it different from the training seed |
| `environments` Robots at once | number | `0` | 0: the task's choice |
| `show` Robots shown in 3D | number | `4` | Their first attempt plays in real time in the 3D view; 0: none |
| `backend` Backend | select | `"Auto"` |  |
| `with_help` With the training help | bool | `false` | Off: the true score, with no curriculum help |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
