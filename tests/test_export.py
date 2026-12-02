"""Downloads: figures, CSV tables, dataset and model bundles."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from nldlab import get_system
from nldlab.analysis import basin_map, bifurcation_diagram_1d, two_parameter_scan
from nldlab.export import (
    basins_tables,
    dataset_bundle,
    dataset_csv,
    diagram_tables,
    figure_bytes,
    two_param_tables,
    zip_bundle,
)
from nldlab.plotting import plot_diagram_1d


@pytest.fixture(scope="module")
def vdp():
    return get_system("vdp_bautin")


def test_figure_formats(vdp):
    d = bifurcation_diagram_1d(vdp, "lam", (-3, 1))
    fig = plot_diagram_1d(d).figure
    assert figure_bytes(fig, "png")[:4] == b"\x89PNG"
    assert figure_bytes(fig, "pdf")[:4] == b"%PDF"
    assert b"<svg" in figure_bytes(fig, "svg")[:400]


def test_diagram_tables(vdp):
    d = bifurcation_diagram_1d(vdp, "lam", (-3, 1))
    t = diagram_tables(d, vdp.states)
    assert {"branch", "lam", "x", "y", "stable", "eig0_re", "eig0_im"} <= set(t["branches"].columns)
    sp = t["special_points"]
    h = sp[sp["type"] == "H"]
    assert len(h) == 1 and abs(h["lam"].iloc[0]) < 1e-6 and "l1" in sp.columns


def test_two_param_tables(vdp):
    res = two_parameter_scan(vdp, "lam", "mu", (-3, 1), np.linspace(-0.9, 0.9, 5))
    t = two_param_tables(res)
    assert len(t["hopf_curve"]) >= 4 and "l1" in t["hopf_curve"]
    assert (t["codim2_points"]["type"] == "GH").any()


def test_basins_and_zip(vdp):
    bm = basin_map(vdp, {"lam": -0.5, "mu": 0.5}, resolution=20, t_end=10)
    t = basins_tables(bm)
    assert len(t["basin_grid"]) == 400
    z = zipfile.ZipFile(io.BytesIO(zip_bundle({**t, "settings.json": {"a": np.float64(1.0), "c": 1 + 2j}})))
    assert set(z.namelist()) == {"basin_grid.csv", "attractors.csv", "fractions.csv", "settings.json"}
    assert json.loads(z.read("settings.json"))["c"] == [1.0, 2.0]


def test_dataset_exports(vdp, tmp_path):
    from nldlab.data import generate_dataset
    ds = generate_dataset(vdp, ["lam"], n_chunks=50, chunk_len=4, dt=0.01, seed=0)
    path = ds.save(tmp_path / "ds")
    df = pd.read_csv(io.BytesIO(dataset_csv(ds)))
    assert len(df) == 50 * 5 and list(df.columns) == ["chunk", "step", "t", "lam", "x", "y"]
    assert np.allclose(df[["x", "y"]].to_numpy().reshape(50, 5, 2), ds.U, atol=1e-6)
    z = zipfile.ZipFile(io.BytesIO(dataset_bundle(path, ds)))
    assert any(n.endswith(".npz") for n in z.namelist()) and "README.txt" in z.namelist()
