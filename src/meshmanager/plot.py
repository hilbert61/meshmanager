"""Drawing of two-dimensional meshes (needs matplotlib).

Counterpart of ``mesh2D_psout.hh`` in MeshManager 2.0. The PostScript
driver is replaced by matplotlib, whose figures can be saved as PDF,
EPS, PNG or SVG with ``ax.figure.savefig``.

matplotlib is an optional dependency (``pip install
meshmanager[plot]``); it is imported only when a function of this
module is called.
"""

from __future__ import annotations

import numpy as np

from .mesh2d import Mesh2D

__all__ = ["plot_cell_data", "plot_mesh", "plot_vertex_data"]

# colours of the item numbers and bullets, as in mesh2D_psout.hh
COLORS = {"v": "black", "f": "red", "r": "blue"}


def _mpl():
    """Import matplotlib, with a clear message if it is missing."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PolyCollection
    except ImportError as exc:      # pragma: no cover - depends on env
        raise ImportError(
            "meshmanager.plot needs matplotlib: "
            "pip install meshmanager[plot]") from exc
    return plt, LineCollection, PolyCollection


def _axes(ax):
    plt, _, _ = _mpl()
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _items(spec, name: str) -> str:
    """Normalize a selection of item kinds to a subset of ``"vfr"``."""
    if spec is True:
        return "vfr"
    if not spec:
        return ""
    spec = str(spec)
    if set(spec) - set("vfr"):
        raise ValueError(f"{name} must be a combination of 'v', 'f', 'r'")
    return spec


def _points(mesh: Mesh2D, kind: str, where: str):
    """Indices and coordinates of the vertices, faces or regions."""
    if kind == "v":
        n, xy = mesh.n_vertex(), mesh.coords
        bnd = np.zeros(n, dtype=bool)
        bnd[mesh.bnd_vrtx_list] = True
    elif kind == "f":
        n, xy = mesh.n_face(), mesh.face_mid_array
        bnd = np.zeros(n, dtype=bool)
        bnd[mesh.bnd_face_list] = True
    else:
        n, xy = mesh.n_region(), mesh.regn_coords_array
        bnd = np.zeros(n, dtype=bool)
        bnd[mesh.bnd_regn_list] = True
    if where == "boundary":
        idx = np.flatnonzero(bnd)
    elif where == "interior":
        idx = np.flatnonzero(~bnd)
    else:
        idx = np.arange(n)
    return idx, xy[idx]


def _finish(ax, mesh: Mesh2D, title) -> None:
    ax.set_aspect("equal")
    ax.autoscale_view()
    if title is None:
        title = mesh.get_mesh_name() or "Mesh"
    if title:
        ax.set_title(title)


def plot_mesh(mesh: Mesh2D, ax=None, *, numbers=False, offset: int = 0,
              bullets=False, where: str = "all", boundary: bool = True,
              bbox: bool = False, dual: str | None = None,
              title=None, color: str = "black", linewidth: float = 0.8,
              fontsize: float = 7.0):
    """Draw the faces of a mesh (``mesh2D_psout::draw_mesh``).

    Parameters
    ----------
    mesh : Mesh2D
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure is created if omitted.
    numbers : bool or str, optional
        Item numbers to write: any combination of ``"v"`` (vertices,
        black), ``"f"`` (faces, red) and ``"r"`` (regions, blue);
        ``True`` means ``"vfr"``.
    offset : int, optional
        Added to the printed numbers (1 gives the numbering of files
        with ``OFFSET 1``).
    bullets : bool or str, optional
        Items marked with a dot, same codes and colours as ``numbers``.
    where : {"all", "boundary", "interior"}
        Restricts numbers and bullets to boundary or interior items.
    boundary : bool, optional
        Draw the boundary faces with a double line width.
    bbox : bool, optional
        Draw the bounding box (dashed).
    dual : {None, "center", "median"}, optional
        Overlay the centre dual (segments joining the centroids of
        adjacent regions, and a centroid to the midpoint of each
        boundary face) or the median dual (segments joining each
        centroid to the midpoints of its faces), in grey.
    title : str or False, optional
        Title; by default the mesh name. ``False`` gives no title.
    color, linewidth, fontsize : optional
        Line colour, line width and size of the numbers.

    Returns
    -------
    matplotlib Axes
        The faces are in a ``LineCollection`` labelled ``"faces"``;
        the other collections are labelled ``"boundary"``,
        ``"dual"`` and ``"bbox"``.
    """
    _, line_collection, _ = _mpl()
    if where not in ("all", "boundary", "interior"):
        raise ValueError("where must be 'all', 'boundary' or 'interior'")
    if dual not in (None, "center", "median"):
        raise ValueError("dual must be None, 'center' or 'median'")
    numbers = _items(numbers, "numbers")
    bullets = _items(bullets, "bullets")
    ax = _axes(ax)
    seg = mesh.coords[mesh.face_vrtx_array]
    bnd = np.zeros(mesh.n_face(), dtype=bool)
    bnd[mesh.bnd_face_list] = True
    inner = seg[~bnd] if boundary else seg
    ax.add_collection(line_collection(inner, colors=color,
                                      linewidths=linewidth, label="faces"))
    if boundary:
        ax.add_collection(line_collection(
            seg[bnd], colors=color, linewidths=2 * linewidth,
            label="boundary"))
    if dual is not None:
        cen, mid = mesh.regn_coords_array, mesh.face_mid_array
        fr = mesh.face_regn_array
        if dual == "center":
            other = np.where(fr[:, 1] >= 0, fr[:, 1], 0)
            end = np.where((fr[:, 1] >= 0)[:, None], cen[other], mid)
            dseg = np.stack((cen[fr[:, 0]], end), axis=1)
        else:
            csr = mesh.regn_face_csr
            reg = np.repeat(np.arange(mesh.n_region()), csr.lengths())
            dseg = np.stack((cen[reg], mid[csr.idx]), axis=1)
        ax.add_collection(line_collection(
            dseg, colors="0.55", linewidths=0.6 * linewidth,
            linestyles="--", label="dual"))
    if bbox:
        x0, y0, x1, y1 = mesh.bbox()
        box = [[(x0, y0), (x1, y0)], [(x1, y0), (x1, y1)],
               [(x1, y1), (x0, y1)], [(x0, y1), (x0, y0)]]
        ax.add_collection(line_collection(
            box, colors="0.3", linewidths=0.6 * linewidth,
            linestyles=":", label="bbox"))
    for kind in bullets:
        _, xy = _points(mesh, kind, where)
        ax.plot(xy[:, 0], xy[:, 1], "o", color=COLORS[kind],
                markersize=3, linestyle="none", label=f"bullets-{kind}")
    for kind in numbers:
        idx, xy = _points(mesh, kind, where)
        for i, (x, y) in zip(idx, xy, strict=True):
            ax.text(x, y, str(int(i) + offset), color=COLORS[kind],
                    fontsize=fontsize, ha="center", va="center")
    _finish(ax, mesh, title)
    return ax


def plot_cell_data(mesh: Mesh2D, values, ax=None, *, cmap="viridis",
                   vmin=None, vmax=None, colorbar: bool = True,
                   edges: bool = True, title=None, label: str = ""):
    """Fill each region with a colour given by one value per region.

    Parameters
    ----------
    mesh : Mesh2D
    values : array_like, shape (n_region,)
    ax : matplotlib Axes, optional
    cmap : str or Colormap, optional
    vmin, vmax : float, optional
        Range of the colour scale (default: range of ``values``).
    colorbar : bool, optional
        Add a colour bar, labelled ``label``.
    edges : bool, optional
        Draw the faces in black over the colours.
    title : str or False, optional
        Title; by default the mesh name.

    Returns
    -------
    matplotlib Axes
        The cells are in a ``PolyCollection`` labelled ``"cells"``.
    """
    plt, _, poly_collection = _mpl()
    values = np.asarray(values, dtype=float)
    if values.shape != (mesh.n_region(),):
        raise ValueError(
            f"values must have shape ({mesh.n_region()},), "
            f"got {values.shape}")
    ax = _axes(ax)
    polys = [mesh.coords[v] for v in mesh.regn_vrtx_csr.to_lists()]
    pc = poly_collection(polys, cmap=cmap, label="cells",
                         edgecolors="black" if edges else "face",
                         linewidths=0.4 if edges else 0.0)
    pc.set_array(values)
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    if colorbar:
        ax.figure.colorbar(pc, ax=ax, label=label)
    _finish(ax, mesh, title)
    return ax


def plot_vertex_data(mesh: Mesh2D, values, ax=None, *, cmap="viridis",
                     vmin=None, vmax=None, colorbar: bool = True,
                     faces: bool = True, markersize: float = 12.0,
                     title=None, label: str = ""):
    """Colour the vertices with one value per vertex.

    Parameters
    ----------
    mesh : Mesh2D
    values : array_like, shape (n_vertex,)
    ax : matplotlib Axes, optional
    cmap, vmin, vmax, colorbar, label : optional
        As in ``plot_cell_data``.
    faces : bool, optional
        Draw the faces in light grey below the points.
    markersize : float, optional
    title : str or False, optional

    Returns
    -------
    matplotlib Axes
        The points are a ``PathCollection`` labelled ``"vertices"``.
    """
    _, line_collection, _ = _mpl()
    values = np.asarray(values, dtype=float)
    if values.shape != (mesh.n_vertex(),):
        raise ValueError(
            f"values must have shape ({mesh.n_vertex()},), "
            f"got {values.shape}")
    ax = _axes(ax)
    if faces:
        ax.add_collection(line_collection(
            mesh.coords[mesh.face_vrtx_array], colors="0.7",
            linewidths=0.5, label="faces"))
    sc = ax.scatter(mesh.coords[:, 0], mesh.coords[:, 1], c=values,
                    s=markersize, cmap=cmap, vmin=vmin, vmax=vmax,
                    label="vertices", zorder=3)
    if colorbar:
        ax.figure.colorbar(sc, ax=ax, label=label)
    _finish(ax, mesh, title)
    return ax
