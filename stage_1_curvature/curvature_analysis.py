# Author: Kareena Sen 

import numpy as np
import trimesh
import igl
import plotly.graph_objects as go
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
STL_FILE = BASE_DIR / "earmold_sample.stl" # load stl file 

m = trimesh.load_mesh(STL_FILE, process=True)

# Correct inconsistent face orientations
m.fix_normals()

V = np.asarray(m.vertices, dtype=np.float64)
F = np.asarray(m.faces, dtype=np.int64)

print("\n--- Mesh Information ---")
print("Number of vertices:", len(V))
print("Number of faces:", len(F))
print("Watertight:", m.is_watertight)
print("Consistent winding:", m.is_winding_consistent)
print("Bounding box dimensions:", m.extents)


# calculate laplace beltrami equations 

L = igl.cotmatrix(V, F)

M = igl.massmatrix(
    V,
    F,
    igl.MASSMATRIX_TYPE_VORONOI
)

mass = M.diagonal()

if np.any(mass <= 0):
    raise ValueError(
        "Mesh contains vertices with invalid mass."
    )

Minv = 1.0 / mass


# calculate mean curvature

HN = Minv[:, None] * (L @ V)

H_mag = 0.5 * np.linalg.norm(HN, axis=1)

N = np.asarray(m.vertex_normals)

H_signed = -0.5 * np.einsum(
    "ij,ij->i", HN, N
)


# ---------------------------------------
# STEP 4: Calculate Gaussian curvature
# ---------------------------------------

K = igl.gaussian_curvature(V, F) * Minv


# identify vertices 

edges = m.edges_unique

edge_counts = np.bincount(
    m.edges_unique_inverse,
    minlength=len(edges)
)

boundary_edges = edges[edge_counts == 1]
boundary_vertices = np.unique(boundary_edges)

nonmanifold_edges = edges[edge_counts > 2]

print("Boundary vertices:", len(boundary_vertices))
print("Non-manifold edges:", len(nonmanifold_edges))

valid = np.ones(len(V), dtype=bool)
valid[boundary_vertices] = False

if not np.any(valid):
    raise ValueError("No interior vertices available.")

# print curvature statues 

print("\n--- Signed Mean Curvature ---")
print("Minimum:", np.min(H_signed[valid]))
print("Maximum:", np.max(H_signed[valid]))
print("Mean:", np.mean(H_signed[valid]))
print("Median:", np.median(H_signed[valid]))

print("\n--- Gaussian Curvature ---")
print("Minimum:", np.min(K[valid]))
print("Maximum:", np.max(K[valid]))
print("Mean:", np.mean(K[valid]))

# visualize signed curvature 

# Limit colour range to reduce the effect
# of extreme curvature outliers.

limit = np.percentile(
    np.abs(H_signed[valid]), 95
)

limit = max(limit, 1e-12)

display_curvature = H_signed.copy()

# Boundary curvature is less reliable.
# Display boundary vertices in neutral colour.
display_curvature[boundary_vertices] = 0

fig = go.Figure(
    data=[
        go.Mesh3d(
            x=V[:, 0],
            y=V[:, 1],
            z=V[:, 2],

            i=F[:, 0],
            j=F[:, 1],
            k=F[:, 2],

            intensity=display_curvature,
            intensitymode="vertex",

            colorscale=[
                [0.0, "blue"],
                [0.5, "white"],
                [1.0, "red"]
            ],

            cmin=-limit,
            cmax=limit,

            colorbar=dict(
                title="Signed Mean Curvature"
            ),

            showscale=True
        )
    ]
)

fig.update_layout(
    title="Earmold Surface Curvature Analysis",
    scene=dict(aspectmode="data")
)


results_dir = BASE_DIR / "results"
results_dir.mkdir(exist_ok=True)

fig.write_html(
    str(results_dir / "curvature_visualization.html")
)

np.savez(
    results_dir / "curvature_data.npz",
    vertices=V,
    faces=F,
    mean_curvature=H_signed,
    mean_curvature_magnitude=H_mag,
    gaussian_curvature=K,
    boundary_vertices=boundary_vertices
)

fig.show()
