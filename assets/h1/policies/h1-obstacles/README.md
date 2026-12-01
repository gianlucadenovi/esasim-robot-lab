# Policy: h1-obstacles

Scenario 4 · Obstacles: everything before, plus bars to step or jump over and blocks to climb, up to 30 cm.

| | |
| --- | --- |
| Robot | unitree_h1.xml (51.62 kg) |
| Control | 50.0 Hz, joint position on 19 joints |
| Inputs | 260 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (19), joint_vel (19), last_action (19), gait_clock (4), height_scan (187) |
| Score | 32.5 % |
| Success rate | 70.4 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 705.5 million steps in 60.0 minutes |
| Motors | hips_yaw_roll: unitree-h1-hip, hips_pitch: unitree-h1-hip, knees: unitree-h1-knee, torso: unitree-h1-hip, ankles: unitree-h1-ankle, arms: unitree-h1-arm |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
