# Policy: h1-stairs-slopes

Scenario 3 · Stairs and slopes: walking up and down stairs and slopes and over rough ground, harder rows as the robot masters easier ones.

| | |
| --- | --- |
| Robot | unitree_h1.xml (51.62 kg) |
| Control | 50.0 Hz, joint position on 19 joints |
| Inputs | 260 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (19), joint_vel (19), last_action (19), gait_clock (4), height_scan (187) |
| Score | 5.4 % |
| Success rate | 86.0 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 595.9 million steps in 60.0 minutes |
| Motors | hips_yaw_roll: unitree-h1-hip, hips_pitch: unitree-h1-hip, knees: unitree-h1-knee, torso: unitree-h1-hip, ankles: unitree-h1-ankle, arms: unitree-h1-arm |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
