# Policy: g1-getup

Getting up: the G1 starts lying on the floor in a pose made by dropping it (on its back, its front, its side, tangled), gets up and stands still with both feet down. Its own policy, separate from walking: when the robot is on the floor, the drive and the tests hand over to it, and back to the walking policy once it stands. At first an upward help on its torso makes getting up possible; the help is taken away as it succeeds. It reads exactly what the walking policy reads.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 290 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (29), joint_vel (29), last_action (29), gait_clock (4), height_map (187) |
| Score | 2.1 % |
| Success rate | 2.1 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 329.4 million steps in 30.0 minutes |
| Motors | hips_pitch: unitree-n7520-14.3, hips_yaw: unitree-n7520-14.3, hips_roll: unitree-n7520-22.5, knees: unitree-n7520-22.5, ankles_pitch: unitree-n5020-16-x2, ankles_roll: unitree-n5020-16-x2, waist_yaw: unitree-n7520-14.3, waist_roll_pitch: unitree-n5020-16-x2, arms: unitree-n5020-16, wrists_roll: unitree-n5020-16, wrists_pitch_yaw: unitree-w4010-25 |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
