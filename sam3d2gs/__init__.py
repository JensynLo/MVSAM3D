"""MVSAM: multi-view SAM 3D Objects -> complete object 3DGS.

Per-view SAM 3D forwards (coarse occupancy + per-voxel SLat features) are aligned to the world with
the known cameras, fused per voxel by visibility, and the voxels no input view sees are completed by
a small learned network. See docs/plan.md.
"""
