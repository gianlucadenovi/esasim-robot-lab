# Policy: h1-walk

Scenario 2 · Walk: walking on flat ground at the commanded speed and turning rate.

| | |
| --- | --- |
| Robot | unitree_h1.xml (51.62 kg) |
| Control | 50.0 Hz, joint position on 19 joints |
| Inputs | 256 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (19), joint_vel (19), last_action (19), height_scan (187) |
| Score | 100.0 % |
| Success rate | 100.0 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 226.6 million steps in 30.0 minutes |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
