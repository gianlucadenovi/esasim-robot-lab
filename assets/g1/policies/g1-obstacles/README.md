# Policy: g1-obstacles

Scenario 4 · Obstacles: everything before (going where it is told, standing still, stairs, slopes, rough ground), plus bars to step or jump over (up to 25 cm) and blocks to climb onto and down from (up to 25 cm), harder rows as it masters easier ones. Continues from Stairs and slopes; its policy is the G1's walking policy for every place.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 103 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (29), joint_vel (29), last_action (29), gait_clock (4) |
| Score | 0.0 % |
| Success rate | 0.0 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 429.2 million steps in 1.0 minutes |
| Motors | hips_pitch: unitree-n7520-14.3, hips_yaw: unitree-n7520-14.3, hips_roll: unitree-n7520-22.5, knees: unitree-n7520-22.5, ankles_pitch: unitree-n5020-16-x2, ankles_roll: unitree-n5020-16-x2, waist_yaw: unitree-n7520-14.3, waist_roll_pitch: unitree-n5020-16-x2, arms: unitree-n5020-16, wrists_roll: unitree-n5020-16, wrists_pitch_yaw: unitree-w4010-25 |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
