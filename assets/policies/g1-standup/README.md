# Policy: g1-standup

The Unitree G1 learns to get up from wherever a fall left it and to stay standing. Each attempt starts lying on the floor in a pose made by dropping the robot; it has 10 s. At first an upward help on its torso makes getting up possible; the help is taken away as it succeeds.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 96 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), joint_pos (29), joint_vel (29), last_action (29) |
| Score | 100.0 % |
| Success rate | 100.0 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 271.2 million steps in 90.0 minutes |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
