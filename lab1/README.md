# Geometric Transformations — 2D & 3D Animations

Lab work by **Ivan Rieznyk, IM-31**.

Two Python scripts demonstrating affine transformations using NumPy and Matplotlib animations.

## Scripts

### `2d.py` — 2D Hexagon Animation
Animates a hexagon undergoing a combined **rotation + translation** transformation using 3×3 homogeneous matrices. The shape orbits around the origin while its trajectory is traced in red.

### `3d.py` — 3D Parallelepiped Animation
Renders a 3D box projected onto 2D using **rotation matrices** (X and Y axes). The edges and faces change color dynamically based on the rotation angle.

## Requirements

```
numpy==2.3.5
matplotlib==3.10.8
```

Install with:

```bash
pip install -r requirements.txt
```

## Run

```bash
python 2d.py
python 3d.py
```
