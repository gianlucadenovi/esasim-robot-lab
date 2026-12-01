# Policy: g1-walk

Scenario 1 · Walk and stand: on flat ground the G1 goes where it is told (forward up to 1 m/s, back up to 0.5 m/s, sideways, turning) and, a quarter of the time, is told to stand: then it finishes its stride, stops and stands still with both feet down instead of stepping on the spot (its gait clock fades out over 0.8 s after a stop). Commands change every 2 to 5 s, as when it is driven, so it practises many starts and stops. Steps pay only while it is asked to move, one foot after the other, always one on the ground; leaning, a bent waist, jerky actions, fast joints and bouncing cost.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 290 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (29), joint_vel (29), last_action (29), gait_clock (4), height_map (187) |
| Score | 95.4 % |
| Success rate | 100.0 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 845.4 million steps in 40.0 minutes |
| Motors | hips_pitch: unitree-n7520-14.3, hips_yaw: unitree-n7520-14.3, hips_roll: unitree-n7520-22.5, knees: unitree-n7520-22.5, ankles_pitch: unitree-n5020-16-x2, ankles_roll: unitree-n5020-16-x2, waist_yaw: unitree-n7520-14.3, waist_roll_pitch: unitree-n5020-16-x2, arms: unitree-n5020-16, wrists_roll: unitree-n5020-16, wrists_pitch_yaw: unitree-w4010-25 |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
