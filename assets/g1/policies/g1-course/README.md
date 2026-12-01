# Policy: g1-course

Scenario 5 · Course: a 25 m course of marketplace objects (Robot training objects, MIT) in a line: a speed bump, rough tiles, a ramp bridge (up, across, down, 40 cm), a 10 cm hurdle, a stair bridge (up, across, down, 60 cm), a 15 cm kerb, stepping stones and a step pyramid. The G1 walks it straight ahead; continues from Obstacles, and tests it on real objects.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 103 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (29), joint_vel (29), last_action (29), gait_clock (4) |
| Score | 92.5 % |
| Success rate | 98.3 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 685.1 million steps in 45.0 minutes |
| Motors | hips_pitch: unitree-n7520-14.3, hips_yaw: unitree-n7520-14.3, hips_roll: unitree-n7520-22.5, knees: unitree-n7520-22.5, ankles_pitch: unitree-n5020-16-x2, ankles_roll: unitree-n5020-16-x2, waist_yaw: unitree-n7520-14.3, waist_roll_pitch: unitree-n5020-16-x2, arms: unitree-n5020-16, wrists_roll: unitree-n5020-16, wrists_pitch_yaw: unitree-w4010-25 |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
