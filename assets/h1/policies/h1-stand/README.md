# Policy: h1-stand

Scenario 1 · Stand: the H1 holds its balance on flat ground, asked to stand still, shoved now and then.

| | |
| --- | --- |
| Robot | unitree_h1.xml (51.62 kg) |
| Control | 50.0 Hz, joint position on 19 joints |
| Inputs | 260 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (19), joint_vel (19), last_action (19), gait_clock (4), height_scan (187) |
| Score | 100.0 % |
| Success rate | 100.0 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 81.4 million steps in 15.0 minutes |
| Motors | hips_yaw_roll: unitree-h1-hip, hips_pitch: unitree-h1-hip, knees: unitree-h1-knee, torso: unitree-h1-hip, ankles: unitree-h1-ankle, arms: unitree-h1-arm |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
