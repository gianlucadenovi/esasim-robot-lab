# Policy: g1-stairs-park

Scenario 4 · Stairs park: 22 marketplace objects (Robot training objects) in two rings round where the robots start, each turned to face them: kerbs, steps of 5 to 30 cm, speed bumps, rough tiles, ramps of 10° and 20°, a side slope, a wave, shallow, concrete, steep and pyramid stairs, bridges, a loading ramp and a platform. The robot goes where it is told (forward, back, sideways, turning, standing still a third of the time, so it often has to stop on a step or a ramp; commands change every 3 to 6 s) and meets them on its way, seeing the ground round it with its lidar: easy ones near, harder ones further out. Continues from Walk and stand.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 290 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (29), joint_vel (29), last_action (29), gait_clock (4), height_map (187) |
| Score | 90.1 % |
| Success rate | 95.9 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 1003.4 million steps in 30.0 minutes |
| Motors | hips_pitch: unitree-n7520-14.3, hips_yaw: unitree-n7520-14.3, hips_roll: unitree-n7520-22.5, knees: unitree-n7520-22.5, ankles_pitch: unitree-n5020-16-x2, ankles_roll: unitree-n5020-16-x2, waist_yaw: unitree-n7520-14.3, waist_roll_pitch: unitree-n5020-16-x2, arms: unitree-n5020-16, wrists_roll: unitree-n5020-16, wrists_pitch_yaw: unitree-w4010-25 |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
