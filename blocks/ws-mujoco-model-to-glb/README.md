# MuJoCo model to GLB

A robot (MJCF and its meshes) posed at a keyframe, as one GLB with its materials: for pictures, previews and catalogs.

Wire the robot's files (its .xml and the meshes it names) to Model. The block poses the robot at a keyframe of the model (Keyframe, empty: the first), and writes every visual geom where MuJoCo puts it, each with its material's colour, metalness, roughness and glow, as one GLB (y up, metres). Large CAD meshes are simplified to at most Triangles per mesh, keeping sharp edges sharp. Compact (on by default) stores positions and normals as integers (glTF KHR_mesh_quantization): about half the size, with no difference to see. Wire the GLB to the Ray tracer for a photoreal picture, to a 3D view, or keep it in the project's assets.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-mujoco-model-to-glb` · version 3 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `model` Model | Files (xml, stl, obj, msh, png) | The MJCF file and the meshes and textures it names Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `glb` GLB | Files (glb) | The posed robot, one GLB |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `model` Model file | text | `""` | The .xml to read when several are wired (empty: the first) |
| `keyframe` Keyframe | text | `""` | The pose (a keyframe of the model; empty: the first) |
| `name` File name | text | `""` | Empty: <model>.preview.glb |
| `max_faces` Triangles per mesh | number | `20000` |  |
| `crease_deg` Sharp edges from (degrees) | number | `40` |  |
| `compact` Compact | bool | `true` | Positions and normals stored as integers (glTF KHR_mesh_quantization, read by three.js, Blender and the Ray tracer): about half the size, no difference to see |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
