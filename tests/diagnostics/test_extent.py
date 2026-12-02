import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from pyrokinetics import Pyro, PyroScan, template_dir
from pyrokinetics.diagnostics.extent import Extent


@pytest.mark.parametrize(
    "gk_code, gk_file",
    [
        ("GS2", template_dir / "outputs" / "GS2_linear" / "gs2.in"),
        ("CGYRO", template_dir / "outputs" / "CGYRO_linear" / "input.cgyro"),
        ("GENE", template_dir / "outputs" / "GENE_linear" / "parameters_0001"),
        ("TGLF", template_dir / "outputs" / "TGLF_linear" / "input.tglf"),
    ],
)
def test_pyro_output(gk_code, gk_file):
    pyro = Pyro(gk_file=gk_file, gk_code=gk_code)
    pyro.load_gk_output()
    output = pyro.gk_output

    Extent(output)
    result = output["extent"]
    bounds = output["bounds"]

    assert "theta" not in result.dims
    assert "field" in result.dims
    assert "phi" in result.field.values
    assert "theta" not in bounds.dims
    assert "field" in bounds.dims
    assert "phi" in bounds.field.values
    theta_units = getattr(output["eigenfunctions"].theta.data, "units", None)
    if theta_units is not None:
        assert result.data.units == theta_units
        assert bounds.data.units == theta_units


def test_pyroscan_output():
    json_path = template_dir / "outputs" / "CGYRO_linear_scan"
    pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)
    pyro_scan.load_gk_output()
    output = pyro_scan.gk_output

    Extent(output)
    result = output["extent"]
    bounds = output["bounds"]

    assert "theta" not in result.dims
    assert "field" in result.dims
    assert "phi" in result.field.values
    assert "theta" not in bounds.dims
    assert "field" in bounds.dims
    assert "phi" in bounds.field.values
    theta_units = getattr(output["eigenfunctions_squared"].theta.data, "units", None)
    if theta_units is not None:
        assert result.data.units == theta_units
        assert bounds.data.units == theta_units


def test_tglf_eigenfunctions_without_fields():
    pyro = Pyro(
        gk_file=template_dir / "outputs" / "TGLF_linear" / "input.tglf",
        gk_code="TGLF",
    )
    pyro.load_gk_output(load_fields=False)
    output = pyro.gk_output
    assert not any(name in output for name in ("phi", "apar", "bpar"))

    Extent(output)

    eigenfunctions = output["eigenfunctions"]
    assert set(output["extent"].dims) == set(eigenfunctions.dims) - {"theta"}
    assert "mode" in output["extent"].dims
    assert np.all(np.isfinite(output["extent"].data))
    assert np.all(output["extent"].data > 0)
    assert_allclose(
        output["extent"].data,
        (output["bounds"].sel(bound="hi") - output["bounds"].sel(bound="lo")).data,
    )

    output.data = output.data.drop_vars("eigenfunctions")
    with pytest.raises(ValueError, match="no eigenfunctions"):
        Extent(output)


def _gs2_output():
    pyro = Pyro(gk_file=template_dir / "outputs" / "GS2_linear" / "gs2.in")
    pyro.load_gk_output()
    return pyro.gk_output


def test_extent_independent_of_phase():
    output = _gs2_output()
    Extent(output)
    expected = output["extent"].data

    theta = output["eigenfunctions"].theta
    phase = np.exp(3j * getattr(theta.data, "magnitude", theta.data))
    output.data["eigenfunctions"] = output["eigenfunctions"] * xr.DataArray(
        phase, dims="theta"
    )
    Extent(output)
    assert_allclose(output["extent"].data, expected)


def test_extent_from_eigenfunctions_squared():
    output = _gs2_output()
    Extent(output)
    expected = output["extent"].data

    squared = np.abs(output["eigenfunctions"]) ** 2
    output.data = output.data.drop_vars(["eigenfunctions", "extent", "bounds"])
    output.data["eigenfunctions_squared"] = squared
    Extent(output)
    assert_allclose(output["extent"].data, expected)


def test_pyroscan_tail_keeps_complex_eigenfunctions(tmp_path):
    json_path = template_dir / "outputs" / "CGYRO_linear_scan"
    pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)
    pyro_scan.load_gk_output(time_mode="tail")
    output = pyro_scan.gk_output
    assert "eigenfunctions_squared" not in output
    assert np.iscomplexobj(output["eigenfunctions"].data.magnitude)
    assert "time" in output["eigenfunctions"].dims
    assert "time" in output["growth_rate"].dims

    # One extent per write in the tail: its spread is the extent's uncertainty
    Extent(output)
    assert "time" in output["extent"].dims

    output.to_netcdf(tmp_path / "pyroscan.nc")
    reloaded = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)
    reloaded.load_gk_output(netcdf_file=tmp_path / "pyroscan.nc")
    assert np.iscomplexobj(reloaded.gk_output["eigenfunctions"].data.magnitude)


def test_extent_on_per_run_theta():
    """Runs on different theta grids: each run's extent is its own."""
    import xarray as xr

    from pyrokinetics.pyroscan import add_quantity

    grids = [np.linspace(-3, 3, 41), np.linspace(-6, 6, 201)]
    arrays = [
        xr.DataArray(np.exp(-(theta**2)), dims="theta", coords={"theta": theta})
        for theta in grids
    ]
    scan_coords = {"kappa": np.arange(2.0)}
    power = add_quantity(
        xr.Dataset(coords=scan_coords), "p", arrays, (2,), scan_coords
    )["p"]
    assert "run_theta" in power.coords

    extent, _ = Extent._compute(power, fraction=0.95)
    for i, array in enumerate(arrays):
        single, _ = Extent._compute(array, fraction=0.95)
        assert np.isclose(extent.isel(kappa=i), single)
