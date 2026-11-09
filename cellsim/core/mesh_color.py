"""
robot/mesh_color.py
==================================================================
Authentic Universal Robots **shell colours** for the visual meshes.

UR ships each link as a COLLADA ``.dae`` split into sub-meshes bound to a small
palette of named materials — the light ``LinkGrey`` shells, the darker
``JointGrey`` housings, ``Black`` rings, and the signature ``URBlue`` accent.
The app renders from ``.stl`` (fast, but geometry-only), which throws that
colour away, so the twin and the exports come out flat white.

Rather than ship the bulky ``.dae`` or a second coloured mesh, we bake a **tiny
per-link colour sidecar** (``<link>.col``): a handful of palette RGBs plus **one
byte per triangle** saying which material it is. A 30 000-triangle link costs
~30 KB. The exporter reads the committed ``.stl`` for geometry and the ``.col``
for colour — no COLLADA parser at runtime.

``.col`` format (little-endian)::

    magic   4s   b"URGC"
    version u8   1
    K       u8   number of palette entries
    palette 3*K  u8  RGB per palette entry (sRGB 0-255)
    faces   N    u8  palette index per triangle  (N = file length - header)

Baking (offline, needs ``pycollada`` + ``scipy``) lives in
:func:`bake_col_from_dae`; the runtime only uses :func:`load_face_palette` and
:func:`face_indices_to_corner_colors`.
==================================================================
"""
from __future__ import annotations

import os
import struct
from typing import Optional, Tuple

import numpy as np

_MAGIC = b"URGC"
_VERSION = 1

#: Fallback shell colour (UR ``LinkGrey``) when a mesh has no ``.col`` sidecar.
DEFAULT_RGB = (209, 209, 209)


# ---------------------------------------------------------------------------
#  Runtime: read a .col sidecar
# ---------------------------------------------------------------------------
def col_path_for(stl_path: str) -> str:
    return os.path.splitext(stl_path)[0] + ".col"


def load_face_palette(stl_path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return ``(palette Kx3 uint8, face_index N uint8)`` for a mesh's ``.col``
    sidecar, or None if it is absent/unreadable."""
    path = col_path_for(stl_path)
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
    except OSError:
        return None
    if len(blob) < 7 or blob[:4] != _MAGIC:
        return None
    version, k = blob[4], blob[5]
    if version != _VERSION or k == 0:
        return None
    off = 6
    palette = np.frombuffer(blob[off:off + 3 * k], dtype=np.uint8).reshape(k, 3)
    faces = np.frombuffer(blob[off + 3 * k:], dtype=np.uint8)
    if len(faces) == 0:
        return None
    return palette.copy(), faces.copy()


def face_indices_to_corner_colors(palette: np.ndarray, faces: np.ndarray,
                                  n_corner_verts: int) -> Optional[np.ndarray]:
    """Expand per-face palette indices to a per-**corner** RGB array (uint8,
    shape ``(3*Nfaces, 3)``) matching the triangle-corner vertex order that
    :func:`robot.web_export._read_stl` returns. Returns None on a size mismatch
    (so the caller falls back to a uniform colour)."""
    faces = np.clip(faces, 0, len(palette) - 1)
    if len(faces) * 3 != n_corner_verts:
        return None
    return np.repeat(palette[faces], 3, axis=0)


# ---------------------------------------------------------------------------
#  Offline: bake a .col from the source .dae (needs pycollada + scipy)
# ---------------------------------------------------------------------------
def _dae_faces_and_colors(dae_bytes: bytes):
    """Assemble a COLLADA link into ``(centroids Mx3, rgb Mx3 uint8)`` — one row
    per triangle, coloured by its bound material's diffuse. Geometry is in the
    same metres frame as the exported ``.stl``."""
    import io
    import collada

    c = collada.Collada(io.BytesIO(dae_bytes))

    def _diffuse_rgb(material) -> Tuple[int, int, int]:
        if material is None:
            return DEFAULT_RGB
        d = getattr(material.effect, "diffuse", None)
        if d is None or isinstance(d, str) or not hasattr(d, "__len__"):
            return DEFAULT_RGB
        rgb = np.clip(np.asarray(d, float).ravel()[:3], 0.0, 1.0)
        return tuple(int(round(v * 255)) for v in rgb)

    centroids, colors = [], []
    for geom in c.scene.objects("geometry"):
        for prim in geom.primitives():
            mat = prim.material                            # capture before convert
            # UR links are polylists of triangles; convert to a triangle set so
            # the index is a clean (T,3). Fall back to reshaping a flat all-tri
            # index. Skip anything that isn't triangles (line/point sets).
            tri = prim
            if hasattr(prim, "triangleset"):
                try:
                    tri = prim.triangleset()
                except Exception:                          # noqa: BLE001
                    tri = prim
            idx = np.asarray(getattr(tri, "vertex_index", []))
            if idx.ndim == 1:
                if idx.size == 0 or idx.size % 3:
                    continue
                idx = idx.reshape(-1, 3)
            if idx.ndim != 2 or idx.shape[1] != 3:
                continue
            tris = np.asarray(tri.vertex)[idx]              # (T, 3, 3)
            centroids.append(tris.mean(axis=1))
            colors.extend([_diffuse_rgb(mat)] * len(tris))
    if not centroids:
        return None, None
    return np.vstack(centroids), np.asarray(colors, dtype=np.uint8)


def bake_col_from_dae(stl_path: str, dae_bytes: bytes) -> Optional[str]:
    """Match the STL's triangles (in file order) to the ``.dae`` material colours
    and write the ``.col`` sidecar next to the STL. Returns the path, or None if
    the colours can't be recovered. Needs ``pycollada`` + ``scipy``."""
    from robot.web_export import _read_stl        # triangle corners, file order
    try:
        from scipy.spatial import cKDTree
    except Exception:                              # noqa: BLE001
        return None

    verts = _read_stl(stl_path)
    if verts is None or len(verts) < 3:
        return None
    stl_centroids = verts.reshape(-1, 3, 3).mean(axis=1)     # (N,3) file order

    dae_centroids, dae_rgb = _dae_faces_and_colors(dae_bytes)
    if dae_centroids is None:
        return None

    # Geometry is identical, so each STL triangle's nearest .dae triangle is an
    # exact positional match — a robust, order-independent colour transfer.
    _, nn = cKDTree(dae_centroids).query(stl_centroids)
    face_rgb = dae_rgb[nn]                                    # (N,3) per face

    palette, face_idx = np.unique(face_rgb, axis=0, return_inverse=True)
    if len(palette) > 255:                                   # never happens for UR
        return None
    face_idx = face_idx.astype(np.uint8)

    out = col_path_for(stl_path)
    with open(out, "wb") as fh:
        fh.write(_MAGIC)
        fh.write(struct.pack("<BB", _VERSION, len(palette)))
        fh.write(np.asarray(palette, np.uint8).tobytes())
        fh.write(face_idx.tobytes())
    return out
