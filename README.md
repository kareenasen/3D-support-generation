
# Stage 1: Surface Curvature Analysis

# Overview

The first stage of the 3D Printing Data Generator for ML project
focuses on geometric analysis of hearing aid earmolds using
discrete differential geometry.

The objective is to investigate the surface curvature of an
earmold using the discrete Laplace–Beltrami operator and identify
geometric features that may help distinguish its inner and outer
surfaces.

This analysis establishes a foundation for subsequent stages of
the project, including model orientation, shadow projection,
support volume estimation, and lattice generation.

## Objectives

- Load and process hearing aid STL meshes.
- Analyze mesh topology and geometric properties.
- Implement the discrete Laplace–Beltrami operator using
  cotangent weights.
- Calculate signed mean curvature, mean curvature magnitude,
  and Gaussian curvature.
- Visualize convex and concave surface regions.
- Export numerical curvature data for subsequent geometric
  analysis and machine learning applications.
- Investigate whether curvature can support inner and outer
  surface segmentation.

## Project Structure

```text
stage_1_curvature/
├── README.md
├── curvature_analysis.py
├── earmold_sample.stl
└── results/
    ├── curvature_visualization.html
    └── curvature_data.npz
```

The results directory is generated automatically when the
script is executed.

## Dependencies

| Library | Purpose |
|---------|---------|
| NumPy | Numerical computations and matrix operations |
| Trimesh | STL loading, mesh processing, and normal correction |
| libigl | Discrete differential geometry and curvature estimation |
| SciPy | Sparse matrix operations |
| Plotly | Interactive 3D visualization |
| pathlib | File and directory management (Python standard library) |

## Installation

Create and activate a Python virtual environment from the
repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies.

```bash
python -m pip install numpy trimesh libigl scipy plotly
```

## Usage

Place the input STL file inside the `stage_1_curvature`
directory.

The default input filename is:

```text
earmold_sample.stl
```

To analyze a different model, modify the following line in
`curvature_analysis.py`:

```python
STL_FILE = BASE_DIR / "earmold_sample.stl"
```

Run the script from the repository root:

```bash
python stage_1_curvature/curvature_analysis.py
```

The script calculates surface curvature, displays an interactive
3D visualization, and exports the results.

## Methodology

### 1. Mesh Loading and Preprocessing

The input STL file is loaded using Trimesh and represented as
a triangular surface mesh.

The mesh consists of:

- V: an n × 3 matrix containing vertex coordinates.
- F: an m × 3 matrix containing triangular face indices.

Mesh processing is enabled, and face orientations are corrected
where possible to improve normal consistency.

The following mesh properties are inspected:

- Number of vertices
- Number of triangular faces
- Watertightness
- Face winding consistency
- Bounding box dimensions
- Boundary vertices
- Non-manifold edges

These properties help assess mesh quality and identify potential
sources of numerical error.

### 2. Discrete Laplace–Beltrami Operator

The Laplace–Beltrami operator is a generalization of the
Laplacian to curved surfaces.

When applied to the surface position, it provides information
about the local bending of the geometry.

Using the adopted sign convention:

$$
\Delta_S \mathbf{x} = -2H\mathbf{n}
$$

where:

- $\Delta_S$ is the Laplace–Beltrami operator.
- $\mathbf{x}$ is the surface position.
- $H$ is the signed mean curvature.
- $\mathbf{n}$ is the unit surface normal.

For a triangular mesh, the operator is approximated using
the cotangent Laplacian and a Voronoi mass matrix:

$$
\Delta_S V \approx M^{-1}LV
$$

where:

- $L$ is the cotangent Laplacian matrix.
- $M$ is the Voronoi mass matrix.
- $V$ is the vertex coordinate matrix.

Implementation:

```python
L = igl.cotmatrix(V, F)

M = igl.massmatrix(
    V, F, igl.MASSMATRIX_TYPE_VORONOI
)

Minv = 1.0 / M.diagonal()

HN = Minv[:, None] * (L @ V)
```

The resulting vector field is used to estimate mean curvature
at each mesh vertex.

### 3. Mean Curvature

Mean curvature describes the average bending of a surface
along its two principal curvature directions.

$$
H = \frac{k_1 + k_2}{2}
$$

where $k_1$ and $k_2$ are the principal curvatures.

The mean curvature magnitude is calculated as:

$$
|H| \approx \frac{1}{2}
\left\|M^{-1}LV\right\|
$$

The signed mean curvature is estimated by projecting the
curvature vector onto the vertex normal:

$$
H \approx -\frac{1}{2}
\left(M^{-1}LV\right)\cdot\mathbf{n}
$$

Implementation:

```python
H_mag = 0.5 * np.linalg.norm(HN, axis=1)

N = np.asarray(m.vertex_normals)

H_signed = -0.5 * np.einsum(
    "ij,ij->i", HN, N
)
```

Signed mean curvature provides information about the local
direction of surface bending.

Assuming consistently oriented outward normals:

| Curvature | Geometric interpretation |
|-----------|--------------------------|
| H > 0 | Locally convex mean bending |
| H < 0 | Locally concave mean bending |
| H ≈ 0 | Near-zero mean curvature |

These measurements are intended to support the investigation
of inner and outer surface regions.

### 4. Gaussian Curvature

Gaussian curvature is defined as the product of the two
principal curvatures:

$$
K = k_1k_2
$$

For an interior vertex of a triangular mesh, Gaussian curvature
can be approximated using the angle defect divided by the
associated vertex area:

$$
K_i \approx
\frac{2\pi-\sum_{j}\theta_{ij}}{A_i}
$$

where:

- $\theta_{ij}$ represents the incident triangle angles.
- $A_i$ is the associated Voronoi vertex area.

Implementation:

```python
K = igl.gaussian_curvature(V, F) * Minv
```

Gaussian curvature provides complementary information about
the local surface geometry.

| Curvature | Geometric interpretation |
|-----------|--------------------------|
| K > 0 | Elliptic or dome-like region |
| K < 0 | Hyperbolic or saddle-like region |
| K ≈ 0 | Locally planar or cylindrical region |

### 5. Boundary and Mesh Quality Analysis

Boundary edges are identified as edges belonging to exactly
one triangular face.

Non-manifold edges are identified as edges belonging to more
than two triangular faces.

Boundary vertices are excluded from the reported curvature
statistics because standard interior curvature estimators may
produce unreliable values at open mesh boundaries.

Non-manifold edges are reported for mesh quality assessment.

### 6. Curvature Visualization

An interactive 3D visualization is generated using Plotly.

Signed mean curvature values are mapped onto the mesh using
a diverging colour scale.

| Colour | Interpretation |
|--------|----------------|
| Blue | Negative signed mean curvature |
| White | Near-zero mean curvature or masked boundary vertices |
| Red | Positive signed mean curvature |

The visualization allows users to rotate, zoom, and inspect
the earmold from different viewing angles.

To reduce the visual influence of extreme curvature values,
the colour scale is limited to the 95th percentile of the
absolute signed mean curvature distribution.

This adjustment affects the visualization only. The original
numerical curvature values are preserved in the exported data.

## Outputs

### Terminal Output

The script reports:

- Mesh geometry and topology information
- Number of boundary vertices
- Number of non-manifold edges
- Minimum, maximum, mean, and median signed mean curvature
- Minimum, maximum, and mean Gaussian curvature

### Interactive Visualization

```text
results/curvature_visualization.html
```

A standalone interactive HTML visualization of the earmold
coloured according to signed mean curvature.

The file can be opened directly in a web browser.

<img width="748" height="746" alt="Screenshot 2026-12-08 at 3 03 56 PM" src="https://github.com/user-attachments/assets/5830e737-7e76-48b4-af0f-966298ce148b" />
<img width="748" height="747" alt="Screenshot 2026-12-08 at 3 04 16 PM" src="https://github.com/user-attachments/assets/67ee05c0-3995-4c90-ab2d-b9b5ec79ba7e" />

### Numerical Data

```text
results/curvature_data.npz
```

A compressed-format NumPy archive containing the following
arrays:

| Array | Description | Shape |
|-------|-------------|-------|
| vertices | Mesh vertex coordinates | (n, 3) |
| faces | Triangular face indices | (m, 3) |
| mean_curvature | Signed mean curvature | (n,) |
| mean_curvature_magnitude | Mean curvature magnitude | (n,) |
| gaussian_curvature | Gaussian curvature | (n,) |
| boundary_vertices | Boundary vertex indices | (b,) |

The exported data can be accessed using:

```python
import numpy as np

data = np.load("results/curvature_data.npz")

vertices = data["vertices"]
faces = data["faces"]
H = data["mean_curvature"]
K = data["gaussian_curvature"]
```

Here, n represents the number of vertices, m represents the
number of faces, and b represents the number of boundary
vertices.

## Validation Strategy

To evaluate the accuracy of the curvature implementation,
future experiments will compare numerical results against
geometries with known analytical curvature.

| Geometry | Mean curvature | Gaussian curvature |
|----------|----------------|--------------------|
| Sphere | 1/R | 1/R² |
| Cylinder (lateral surface) | 1/(2R) | 0 |
| Plane | 0 | 0 |

Potential validation metrics include:

- Mean absolute error
- Root mean squared error
- Relative percentage error for nonzero reference values
- Sensitivity to mesh resolution
- Sensitivity to irregular triangulation

Validation will help establish the reliability of the
curvature estimates before they are used for automated
surface segmentation.

## Current Limitations

- Curvature alone does not uniquely distinguish inner and
  outer surfaces.
- Signed curvature depends on the orientation of surface
  normals.
- Curvature estimates may be sensitive to mesh resolution,
  irregular triangulation, and geometric noise.
- Boundary curvature values are excluded from statistics but
  retained in the exported numerical data.
- Non-manifold edges are detected but are not automatically
  repaired or excluded from curvature calculations.
- STL files do not explicitly define measurement units.
  Mean curvature is expressed in inverse coordinate units,
  and Gaussian curvature in inverse squared coordinate units.
- The current implementation does not perform automated
  surface segmentation or model orientation.

## Future Development

The next steps include:

- Validate curvature estimates using analytical geometries.
- Evaluate curvature distributions across multiple earmolds.
- Investigate curvature-based surface segmentation.
- Combine curvature, surface normals, and mesh connectivity
  to distinguish inner and outer surfaces.
- Determine an appropriate printing orientation.
- Generate the projected shadow area.
- Estimate the required support volume.
- Generate geometry-specific lattice support structures.

## References

1. libigl: Geometry Processing Library.
   https://libigl.github.io/

2. Trimesh Documentation.
   https://trimesh.org/

3. Plotly Python Documentation.
   https://plotly.com/python/

4. Zhang et al. (2025). Topology-controlled Laplace–Beltrami
   operator on point clouds based on persistent homology.
   https://doi.org/10.1016/j.gmod.2025.101261

## Development Status

1. The curvature computation and visualization pipeline has
been implemented. Numerical validation and automated inner
and outer surface identification remain areas of ongoing
investigation.
