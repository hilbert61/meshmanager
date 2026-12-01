import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from meshmanager.generators import quad_mesh, voronoi_mesh  # noqa: E402
from meshmanager.plot import (  # noqa: E402
    plot_cell_data,
    plot_mesh,
    plot_vertex_data,
)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def coll(ax, label):
    return [c for c in ax.collections if c.get_label() == label]


def test_plot_mesh_faces_and_boundary():
    m = quad_mesh(3)
    ax = plot_mesh(m)
    inner, = coll(ax, "faces")
    bnd, = coll(ax, "boundary")
    assert len(inner.get_segments()) + len(bnd.get_segments()) == m.n_face()
    assert len(bnd.get_segments()) == m.n_bface()
    assert bnd.get_linewidth()[0] == 2 * inner.get_linewidth()[0]
    assert ax.get_title() == m.get_mesh_name()
    ax = plot_mesh(m, boundary=False, title=False)
    assert len(coll(ax, "faces")[0].get_segments()) == m.n_face()
    assert not coll(ax, "boundary") and ax.get_title() == ""


def test_plot_mesh_numbers_and_offset():
    m = quad_mesh(2)
    ax = plot_mesh(m, numbers=True)
    texts = [t.get_text() for t in ax.texts]
    assert len(texts) == m.n_vertex() + m.n_face() + m.n_region()
    ax = plot_mesh(m, numbers="r", offset=1)
    assert sorted(t.get_text() for t in ax.texts) == ["1", "2", "3", "4"]
    assert {t.get_color() for t in ax.texts} == {"blue"}
    ax = plot_mesh(m, numbers="v", where="interior")
    assert [t.get_text() for t in ax.texts] == ["4"]
    ax = plot_mesh(m, numbers="f", where="boundary")
    assert len(ax.texts) == m.n_bface()


def test_plot_mesh_bullets_dual_bbox():
    m = voronoi_mesh(15, seed=2)
    ax = plot_mesh(m, bullets="vr", dual="center", bbox=True)
    lines = {ln.get_label(): ln for ln in ax.lines}
    assert len(lines["bullets-v"].get_xdata()) == m.n_vertex()
    assert len(lines["bullets-r"].get_xdata()) == m.n_region()
    assert len(coll(ax, "dual")[0].get_segments()) == m.n_face()
    assert len(coll(ax, "bbox")[0].get_segments()) == 4
    ax = plot_mesh(m, dual="median")
    nf_r = m.regn_face_csr.lengths().sum()
    assert len(coll(ax, "dual")[0].get_segments()) == nf_r


def test_plot_cell_and_vertex_data(tmp_path):
    m = voronoi_mesh(15, seed=2)
    ax = plot_cell_data(m, m.regn_area_array, label="area")
    cells, = coll(ax, "cells")
    assert len(cells.get_paths()) == m.n_region()
    assert np.array_equal(cells.get_array(), m.regn_area_array)
    assert len(ax.figure.axes) == 2           # with colour bar
    ax.figure.savefig(tmp_path / "cells.png")
    ax.figure.savefig(tmp_path / "cells.pdf")
    assert (tmp_path / "cells.png").stat().st_size > 0
    assert (tmp_path / "cells.pdf").stat().st_size > 0
    ax = plot_vertex_data(m, m.coords[:, 0], colorbar=False)
    pts, = coll(ax, "vertices")
    assert len(pts.get_offsets()) == m.n_vertex()
    assert len(ax.figure.axes) == 1


def test_plot_on_given_axes():
    fig, axs = plt.subplots(1, 2)
    m = quad_mesh(2)
    assert plot_mesh(m, ax=axs[1]) is axs[1]
    assert not axs[0].collections


def test_plot_errors():
    m = quad_mesh(2)
    with pytest.raises(ValueError, match="numbers"):
        plot_mesh(m, numbers="x")
    with pytest.raises(ValueError, match="where"):
        plot_mesh(m, where="edge")
    with pytest.raises(ValueError, match="dual"):
        plot_mesh(m, dual="other")
    with pytest.raises(ValueError, match="shape"):
        plot_cell_data(m, np.ones(3))
    with pytest.raises(ValueError, match="shape"):
        plot_vertex_data(m, np.ones(3))


def test_missing_matplotlib_message(monkeypatch):
    import builtins

    import meshmanager.plot as mp
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match=r"meshmanager\[plot\]"):
        mp.plot_mesh(quad_mesh(1))
