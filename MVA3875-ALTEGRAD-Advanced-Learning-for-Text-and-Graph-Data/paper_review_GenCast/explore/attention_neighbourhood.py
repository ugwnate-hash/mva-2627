"""Figure: which mesh nodes one query node attends to in GenCast's processor.

GenCast (Appendix D.3): 6-refined icosahedral mesh, each node attends to itself and
to every node within its 32-hop neighbourhood on the mesh.

attention_neighbourhood.png
    left:  what "k hops" means on the mesh (k = 0..3, zoomed patch)
    right: the actual 32-hop neighbourhood of one node on the 6-refined mesh
attention_globe.png
    the right panel alone (used on the slide)

Also prints neighbourhood size / radius statistics used on the slide.

Usage (from the repo root, inside WSL):
    .venv/bin/python <this file> [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.collections import LineCollection, PolyCollection
from scipy.sparse.csgraph import shortest_path

from sphere_vs_graph_laplacian import icosphere

_here = Path(__file__).resolve().parent
_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--out", type=Path, default=_here / "figures")
out = _parser.parse_args().out
out.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY = "#143c6e", "#d76e1e", "#d9d9d9"
K = 32


def mesh_graph(refine):
    v, f = icosphere(refine)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    n = len(v)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return v, f, e, (A + A.T).tocsr()


def lonlat_to_xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def view_basis(c):
    """Orthonormal (right, up, towards-viewer) basis with c at the centre of the view."""
    z = c / np.linalg.norm(c)
    up = np.array([0.0, 0.0, 1.0]) - z[2] * z
    up /= np.linalg.norm(up)
    return np.cross(up, z), up, z


v, faces, e, A = mesh_graph(6)
n = len(v)

# ---- statistics -------------------------------------------------------------
rng = np.random.default_rng(0)
idx = np.r_[0, rng.choice(n, 200, replace=False)]  # node 0 is one of the 12 pentagon vertices
D = shortest_path(A, unweighted=True, indices=idx)
ball = (D <= K).sum(1)
radius = [np.degrees(np.arccos(np.clip(v[D[k] <= K] @ v[i], -1, 1))).max() for k, i in enumerate(idx)]
edge_deg = np.degrees(np.arccos(np.clip((v[e[:, 0]] * v[e[:, 1]]).sum(1), -1, 1)))
print(f"mesh: {n} nodes, {len(e)} undirected edges, mean edge {edge_deg.mean():.2f} deg")
print(f"{K}-hop ball: mean {ball.mean():.0f} nodes ({ball.mean() / n:.1%} of mesh), "
      f"min {ball.min()} (pentagon), max {ball.max()}; radius {np.mean(radius):.1f} deg")
print(f"hop eccentricity: mean {D.max(1).mean():.0f}, max {D.max():.0f}")
print(f"attention pairs per head per block: full {n**2:.2e}, local {ball.mean() * n:.2e} "
      f"(x{n / ball.mean():.1f} fewer); full on 0.25 deg grid {(721 * 1440) ** 2:.2e}")

def draw_globe(fig, ax):
    """Whole globe, orthographic view centred slightly off the query."""
    right, up, z = view_basis(lonlat_to_xyz(10, 30))
    P = np.c_[v @ right, v @ up]
    front = v @ z > 0
    cmap = matplotlib.colors.ListedColormap(plt.cm.Blues_r(np.linspace(0.05, 0.75, 256)))
    fvis = faces[front[faces].all(1)]
    fhop = hop[fvis].max(1)
    fin = fhop <= K
    ax.add_collection(PolyCollection(P[fvis[~fin]], facecolors="#f2f2f2", edgecolors="none", rasterized=True))
    sc = PolyCollection(P[fvis[fin]], array=fhop[fin], cmap=cmap, edgecolors="none", rasterized=True)
    sc.set_clim(0, K)
    ax.add_collection(sc)
    ax.scatter(*P[q], s=60, c=ORANGE, edgecolor="white", zorder=3)
    # Graticule every 30 deg for orientation.
    t = np.linspace(-180, 180, 361)
    for lat in range(-60, 90, 30):
        xyz = lonlat_to_xyz(t, np.full_like(t, lat)).T
        vis = xyz @ z > 0
        ax.plot(*np.where(vis[:, None], np.c_[xyz @ right, xyz @ up], np.nan).T, c="k", lw=0.3, alpha=0.4)
    t = np.linspace(-90, 90, 181)
    for lon in range(-180, 180, 30):
        xyz = lonlat_to_xyz(np.full_like(t, lon), t).T
        vis = xyz @ z > 0
        ax.plot(*np.where(vis[:, None], np.c_[xyz @ right, xyz @ up], np.nan).T, c="k", lw=0.3, alpha=0.4)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, lw=0.8, color="k"))
    ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02); ax.set_aspect("equal"); ax.set_axis_off()
    ax.set_title(f"{K}-hop neighbourhood: {int((hop <= K).sum())} of {n} nodes", fontsize=9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 8, 16, 24, 32])
    cb.set_label("hops from query", fontsize=8); cb.ax.tick_params(labelsize=7)



# ---- figure -----------------------------------------------------------------
fig, (axl, axr) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})

# Query node: closest mesh node to Paris.
q = int(np.argmax(v @ lonlat_to_xyz(2.35, 48.85)))
hop = shortest_path(A, unweighted=True, indices=q)

# Left: zoomed patch, hops 0..3.
right, up, z = view_basis(v[q])
P = np.c_[v @ right, v @ up]
patch = hop <= 5
seg = e[patch[e[:, 0]] & patch[e[:, 1]]]
axl.add_collection(LineCollection(P[seg], colors=GREY, lw=1.0, zorder=1))
cols = [ORANGE, "#2f6aa8", "#6f9fd0", "#b3cdea"]
for k in range(4):
    m = hop == k
    axl.scatter(*P[m].T, s=110 if k == 0 else 45, c=cols[k], edgecolor=BLUE if k == 0 else "none",
                zorder=4 - k, label="query $i$" if k == 0 else f"{k} hop{'s' if k > 1 else ''}")
m = patch & (hop > 3)
axl.scatter(*P[m].T, s=14, c=GREY, zorder=2)
r = np.abs(P[hop <= 4]).max()
axl.set_xlim(-r, r); axl.set_ylim(-r, r); axl.set_aspect("equal"); axl.set_axis_off()
axl.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8, frameon=False, handletextpad=0.2)
axl.set_title("$k$-hop neighbourhood on the mesh", fontsize=10)

# Right: whole globe.
draw_globe(fig, axr)

fig.tight_layout()
fig.savefig(out / "attention_neighbourhood.png", dpi=200)
print("saved", out / "attention_neighbourhood.png")

fig, ax = plt.subplots(figsize=(3.4, 3.1))
draw_globe(fig, ax)
fig.tight_layout()
fig.savefig(out / "attention_globe.png", dpi=200)
print("saved", out / "attention_globe.png")
