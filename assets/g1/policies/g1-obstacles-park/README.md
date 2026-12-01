# Policy: g1-obstacles-park

Scenario 5 · Obstacles park: 24 marketplace objects (Robot training objects) in two rings round where the robots start: hurdles of 10 and 25 cm, a pipe and cinder blocks to step over, a pallet, a 30 cm block, a plank bridge, kerbs, stepping stones, a gap between two platforms, a balance beam, a doorway, a narrow corridor, a bench, a jersey barrier, boxes, a crate and a cone it can push, steps and a ramp. Going where it is told (commands change every 3 to 6 s, standing still a third of the time, so it often has to stop on or among the objects), it steps, climbs and jumps over or gets round them, seeing the ground round it with its lidar. Continues from the Stairs park; its policy is the G1's walking policy for every place.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 290 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (29), joint_vel (29), last_action (29), gait_clock (4), height_map (187) |
| Score | 90.4 % |
| Success rate | 95.7 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 1037.3 million steps in 30.0 minutes |
| Motors | hips_pitch: unitree-n7520-14.3, hips_yaw: unitree-n7520-14.3, hips_roll: unitree-n7520-22.5, knees: unitree-n7520-22.5, ankles_pitch: unitree-n5020-16-x2, ankles_roll: unitree-n5020-16-x2, waist_yaw: unitree-n7520-14.3, waist_roll_pitch: unitree-n5020-16-x2, arms: unitree-n5020-16, wrists_roll: unitree-n5020-16, wrists_pitch_yaw: unitree-w4010-25 |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
