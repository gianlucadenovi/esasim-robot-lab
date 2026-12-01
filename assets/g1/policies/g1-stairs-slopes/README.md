# Policy: g1-stairs-slopes

Scenario 3 · Stairs and slopes: the G1 goes where it is told (as in the walk: forward, back, sideways, turning, and standing still a fifth of the time) up and down stairs (up to 15 cm steps), slopes and rough ground, harder rows as it masters easier ones. Continues from the walk and keeps practising everything the walk does.

| | |
| --- | --- |
| Robot | unitree_g1.xml (33.34 kg) |
| Control | 50.0 Hz, joint position on 29 joints |
| Inputs | 103 numbers: base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_command (3), joint_pos (29), joint_vel (29), last_action (29), gait_clock (4) |
| Score | 1.9 % |
| Success rate | 22.7 % |
| Trained on | NVIDIA GeForce RTX 3070 (MuJoCo Warp), 427.9 million steps in 56.8 minutes |
| Motors | hips_pitch: unitree-n7520-14.3, hips_yaw: unitree-n7520-14.3, hips_roll: unitree-n7520-22.5, knees: unitree-n7520-22.5, ankles_pitch: unitree-n5020-16-x2, ankles_roll: unitree-n5020-16-x2, waist_yaw: unitree-n7520-14.3, waist_roll_pitch: unitree-n5020-16-x2, arms: unitree-n5020-16, wrists_roll: unitree-n5020-16, wrists_pitch_yaw: unitree-w4010-25 |

Files: `policy.onnx` (run it: inputs as in `card.json`, normalization included), `policy.pt` (continue training), `card.json`.
