import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from pyrokinetics import Pyro, template_dir
from pyrokinetics.pyroscan import PyroScan
from pyrokinetics.units import ureg as units

docs_dir = Path(__file__).parent.parent / "docs"
sys.path.append(str(docs_dir))
from examples import example_SCENE  # noqa


@pytest.fixture(scope="module")
def nonlinear_tmp_path(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("test_pyroscan_gk_output_reader")
    return tmp_dir


@pytest.mark.parametrize(
    "json_dir  ",
    [
        ("CGYRO_linear_scan"),
    ],
)
def test_pyroscan_read_linear(json_dir):
    json_path = template_dir / "outputs" / json_dir
    pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)

    pyro_scan.load_gk_output()
    assert "growth_rate" in pyro_scan.gk_output.data.data_vars
    assert "mode_frequency" in pyro_scan.gk_output.data.data_vars


@pytest.mark.parametrize(
    " json_dir, zip_path",
    [
        (
            "TGLF_transport_scan",
            template_dir / "outputs" / "TGLF_transport_scan" / "pyroscan_nonlinear.zip",
        ),
    ],
)
def test_pyroscan_read_tglf_nonlinear(json_dir, zip_path, nonlinear_tmp_path):
    json_path = nonlinear_tmp_path / json_dir
    shutil.unpack_archive(zip_path, json_path)
    pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)
    assert pyro_scan.base_pyro.gk_code == "TGLF"

    pyro_scan.load_gk_output(load_fields=False)
    data = pyro_scan.gk_output.data
    assert "phi" not in data.data_vars
    assert "bpar" not in data.data_vars
    assert "apar" not in data.data_vars
    assert "ky" in data.coords
    assert data.coords["ky"].size > 0
    assert "gamma_exb" in data.coords
    assert data.coords["gamma_exb"].size > 0
    assert len(data.coords["gamma_exb"].attrs) > 0
    assert "field" in data.coords
    assert data.coords["field"].size > 0

    pyro_scan.load_gk_output(load_fluxes=False)
    data = pyro_scan.gk_output.data
    assert "particle" not in data.data_vars
    assert "heat" not in data.data_vars
    assert "momentum" not in data.data_vars

    pyro_scan.load_gk_output(load_fields=True)
    assert "phi" in pyro_scan.gk_output.data.data_vars

    pyro_scan.load_gk_output(load_fluxes=True)
    data = pyro_scan.gk_output.data
    assert "particle" in data.data_vars
    assert "heat" in data.data_vars
    assert "momentum" in data.data_vars


@pytest.mark.parametrize(
    " json_dir, zip_path",
    [
        (
            "CGYRO_nonlinear_scan",
            template_dir
            / "outputs"
            / "CGYRO_nonlinear_scan"
            / "pyroscan_nonlinear.zip",
        ),
    ],
)
def test_pyroscan_read_nonlinear(json_dir, zip_path, nonlinear_tmp_path):
    json_path = nonlinear_tmp_path / json_dir
    shutil.unpack_archive(zip_path, json_path)
    pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)

    pyro_scan.load_gk_output(load_fields=False)
    assert "phi" not in pyro_scan.gk_output.data.data_vars
    assert "bpar" not in pyro_scan.gk_output.data.data_vars
    assert "apar" not in pyro_scan.gk_output.data.data_vars

    pyro_scan.load_gk_output(load_fluxes=False)
    assert "particle" not in pyro_scan.gk_output.data.data_vars
    assert "heat" not in pyro_scan.gk_output.data.data_vars
    assert "momentum" not in pyro_scan.gk_output.data.data_vars

    # By default (time_mode="average") fields are |phi|**2 averaged in time,
    # stored under their own name
    pyro_scan.load_gk_output(load_fields=True)
    data = pyro_scan.gk_output.data
    assert "phi" not in data.data_vars
    phi_squared = data["phi_squared"]
    assert {"kx", "ky"} <= set(phi_squared.dims)
    assert "time" not in phi_squared.dims
    assert not np.iscomplexobj(phi_squared.data.magnitude)
    assert np.all(phi_squared.data.magnitude >= 0)

    # ...or keep the complex time trace
    pyro_scan.load_gk_output(time_mode="trace")
    phi = pyro_scan.gk_output.data["phi"]
    assert {"time", "kx", "ky"} <= set(phi.dims)
    assert np.iscomplexobj(phi.data.magnitude)
    assert phi_squared.data.units == phi.data.units**2
    assert "time" in pyro_scan.gk_output.data["heat"].dims

    # ...or take the last time
    pyro_scan.load_gk_output(time_mode="last")
    assert "time" not in pyro_scan.gk_output.data["phi"].dims
    assert "time" not in pyro_scan.gk_output.data["heat"].dims

    pyro_scan.load_gk_output(load_fluxes=True)
    assert "particle" in pyro_scan.gk_output.data.data_vars
    assert "heat" in pyro_scan.gk_output.data.data_vars
    assert "momentum" in pyro_scan.gk_output.data.data_vars


def test_pyroscan_netcdf_with_physical_units(nonlinear_tmp_path):
    """
    Saving a PyroScan ``gk_output`` with physical units produces a netCDF
    whose unit strings include the base pyro's normalisation run name
    (e.g. ``nref_electron_pyroscan_base0000``). Reloading via a pyroscan
    built from the original CGYRO input — which does not know about those
    run-specific units — must still work.

    Fix contract:
      * Saved netCDF carries generic simulation units (no run-name suffix).
      * Loading a netCDF auto-detects ``pyroscan_norms.json`` next to the
        scan so the base pyro's references can be restored.
    """
    import netCDF4 as nc

    zip_path = (
        template_dir
        / "outputs"
        / "CGYRO_nonlinear_scan_units"
        / "pyroscan_nonlinear_units.zip"
    )
    scan_dir = nonlinear_tmp_path / "scan_with_units"
    shutil.unpack_archive(zip_path, scan_dir)

    ps = PyroScan(pyroscan_json=scan_dir / "pyroscan.json", load_base_pyro=True)
    assert ps._pyro_dict is None  # a loaded scan builds its run Pyros on first use
    ps.load_gk_output()

    nc_path = scan_dir / "pyroscan_output.nc"
    ps.gk_output.to_netcdf(nc_path)

    # The saved netCDF must not carry unit strings tied to the writer's
    # normalisation run name — those cannot be resolved by a fresh pyro.
    writer_name = ps.base_pyro.norms.name
    with nc.Dataset(nc_path) as dset:
        for vname, var in dset.variables.items():
            unit_str = getattr(var, "units", "")
            assert writer_name not in unit_str, (
                f"Variable '{vname}' saved with run-specific unit "
                f"suffix: '{unit_str}'"
            )

    # Reload via a pyro built from the original CGYRO nonlinear input
    # that sits alongside the scan fixture (NOT the pyroscan_base.input
    # inside the zip). This represents the user's on-disk CGYRO input
    # and has no reference values of its own — the fix must recover
    # them from pyroscan_norms.json in the scan directory.
    orig_cgyro_input = (
        template_dir / "outputs" / "CGYRO_nonlinear_scan_units" / "input.cgyro"
    )
    fresh_pyro = Pyro(gk_file=orig_cgyro_input)
    alte_vals = np.array([2.0, 3.0, 4.0]) / fresh_pyro.norms.units.lref_minor_radius
    fresh_ps = PyroScan(
        fresh_pyro,
        parameter_dict={"alte": alte_vals},
        base_directory=scan_dir,
    )
    fresh_ps.add_parameter_key("alte", "local_species", ["electron", "inverse_lt"])

    fresh_ps.load_gk_output(netcdf_file=nc_path)

    loaded = fresh_ps.gk_output.data
    assert "particle" in loaded.data_vars
    assert "heat" in loaded.data_vars
    assert "phi_squared" in loaded.data_vars

    # chunks: the same output, read lazily (dask) until computed
    fresh_ps.load_gk_output(netcdf_file=nc_path, chunks={"alte": 1})
    lazy = fresh_ps.gk_output.data
    assert type(lazy["heat"].data.magnitude).__name__ == "Array"  # dask
    for name in ("particle", "heat", "phi_squared"):
        xr.testing.assert_identical(lazy[name].compute(), loaded[name])


@pytest.mark.parametrize(
    "json_dir, zip_path",
    [
        (
            "TGLF_transport_scan",
            template_dir / "outputs" / "TGLF_transport_scan" / "pyroscan_nonlinear.zip",
        ),
    ],
)
def test_pyroscan_read_faulty(json_dir, zip_path, nonlinear_tmp_path):
    json_path = nonlinear_tmp_path / json_dir
    shutil.unpack_archive(zip_path, json_path)
    pyro_scan = PyroScan(
        pyroscan_json=json_path / "pyroscan_faulty.json", load_base_pyro=True
    )

    pyro_scan.load_gk_output()
    print(pyro_scan.gk_output)
    assert "growth_rate" in pyro_scan.gk_output.data.data_vars
    assert not all(
        x is None for x in pyro_scan.gk_output.data["growth_rate"].sel(mode=0)
    )


def assert_close_or_equal(attr, left_pyroscan, right_pyroscan):
    left = getattr(left_pyroscan, attr)
    right = getattr(right_pyroscan, attr)

    if attr == "parameter_dict":
        assert left.keys() == right.keys()
        norms = left_pyroscan.base_pyro.norms
        for left_value, right_value in zip(left.values(), right.values()):
            # write() always converts to pyrokinetics simulation units, so apply
            # the same conversion to the left side before comparing.
            if hasattr(left_value, "convert_physical_units"):
                left_mag = left_value.convert_physical_units(norms).magnitude
            else:
                left_mag = getattr(left_value, "magnitude", left_value)
            right_mag = getattr(right_value, "magnitude", right_value)
            assert np.allclose(left_mag, right_mag)
    elif attr == "pyroscan_json":
        norms = left_pyroscan.base_pyro.norms
        for json_key in left.keys():
            if json_key == "parameter_dict":
                assert left[json_key].keys() == right[json_key].keys()
                for left_value, right_value in zip(
                    left[json_key].values(), right[json_key].values()
                ):
                    if hasattr(left_value, "convert_physical_units"):
                        left_mag = left_value.convert_physical_units(norms).magnitude
                    else:
                        left_mag = getattr(left_value, "magnitude", left_value)
                    right_mag = getattr(right_value, "magnitude", right_value)
                    assert np.allclose(left_mag, right_mag)
            else:
                assert json_key in right.keys()
                if isinstance(left[json_key], (str, list, type(None), dict, Path)):
                    assert np.all(left[json_key] == right[json_key])
                else:
                    assert np.allclose(
                        left[json_key], right[json_key]
                    ), f"{left} != {right}"
    else:
        if isinstance(left, (str, list, type(None), dict, Path)):
            assert np.all(left == right)
        else:
            assert np.allclose(left, right), f"{left} != {right}"


PYROSCAN_CONFIGS = [
    # Simple numerics scan
    {"parameter_dict": {"ky": np.array([0.1, 0.2])}, "runfile_dict": None},
    # Local geometry scan
    {"parameter_dict": {"kappa": np.array([0.1, 0.2, 0.3])}, "runfile_dict": None},
    # Species gradient scan
    {
        "parameter_dict": {"electron_temp_gradient": np.array([1.0, 2.0])},
        "runfile_dict": None,
    },
    # Runfile dict with string keys — tests new feature
    {
        "parameter_dict": {"beta": np.array([0.005, 0.01])},
        "runfile_dict": {
            "beta_0.005": "this_file_has_a_beta_005",
            "beta_0.01": "this_file_has_a_beta_010",
        },
        "parameter_keys": [
            {"key": "beta", "attr": "numerics", "location": ["beta"]},
        ],
    },
    {
        "parameter_dict": {
            # Typical ky unit: 1/rho_ref in GENE/GS2
            "ky": np.array([0.1, 0.2])
            / units.rhoref_pyro
        },
        "runfile_dict": None,
    },
]


@pytest.fixture(params=PYROSCAN_CONFIGS)
def param_pyroscan(request, tmp_path):
    cfg = request.param

    pyro = example_SCENE.main(tmp_path)

    ps = PyroScan(
        pyro,
        parameter_dict=cfg["parameter_dict"],
        runfile_dict=cfg.get("runfile_dict"),
        base_directory=tmp_path,
    )

    # Apply additional parameter key mappings if provided
    for pk in cfg.get("parameter_keys", []):
        ps.add_parameter_key(
            parameter_key=pk["key"],
            parameter_attr=pk["attr"],
            parameter_location=pk["location"],
        )

    return ps


def test_read_write_parametrized(param_pyroscan, tmp_path):
    """Runs read/write comparison on all parametrized PyroScan configurations."""

    ps = param_pyroscan

    # Write the pyroscan
    ps.write(file_name="param_test.in", base_directory=tmp_path)

    # Read it back
    loaded = PyroScan(ps.base_pyro, pyroscan_json=tmp_path / "pyroscan.json")

    for attr in [
        "base_directory",
        "file_name",
        "p_prime_type",
        "parameter_dict",
        "parameter_map",
        "parameter_separator",
        "pyroscan_json",
        "run_directories",
        "value_fmt",
        "value_size",
    ]:
        assert_close_or_equal(attr, ps, loaded)


def test_runfile_dict_tuple_migration(tmp_path):
    """Ensure tuple keys in runfile_dict are migrated to strings."""

    pyro = example_SCENE.main(tmp_path)

    # PyroScan canonicalises parameter_dict values to pyrokinetics simulation
    # units at construction, so runfile_dict keys must use the post-conversion
    # magnitudes (format_single_run_name uses the raw magnitude string).
    ky_vals = np.array([0.1, 0.2]) / units.rhoref_unit
    ky_pyro_mag = ky_vals.convert_physical_units(pyro.norms).magnitude

    old_style = {(f"ky_{v}",): f"dir{i + 1}" for i, v in enumerate(ky_pyro_mag)}

    ps = PyroScan(
        pyro,
        parameter_dict={"ky": ky_vals},
        runfile_dict=old_style,
        base_directory=tmp_path,
    )

    ps.write(file_name="migrate.in", base_directory=tmp_path)

    loaded = PyroScan(pyro, pyroscan_json=tmp_path / "pyroscan.json")

    assert all(isinstance(k, str) for k in loaded.runfile_dict.keys())


def test_format_run_name():
    scan = PyroScan(Pyro(gk_code="GS2"), value_separator="|", parameter_separator="@")

    assert scan.format_single_run_name({"ky": 0.1, "nx": 55}) == "ky|0.10@nx|55.00"


def test_format_run_name_units():
    scan = PyroScan(Pyro(gk_code="GS2"), value_separator="|", parameter_separator="@")

    assert (
        scan.format_single_run_name(
            {"ky": 0.1 * units.rhoref_pyro**-1, "nx": 55 * units.dimensionless}
        )
        == "ky|0.10@nx|55.00"
    )


def test_create_single_run():
    scan = PyroScan(
        Pyro(gk_code="GS2"),
        base_directory="some_dir",
        value_separator="|",
        parameter_separator="@",
    )

    run_parameters = {"ky": 0.1, "nx": 55}
    name, new_run = scan.create_single_run(run_parameters)

    assert name == scan.format_single_run_name(run_parameters)
    assert new_run.file_name == "input.in"
    assert new_run.run_directory == Path(f"./some_dir/{name}").absolute()
    assert new_run.run_parameters == run_parameters


def test_close_run_names_widen_precision():
    """
    Two distinct scan points that round to the same directory name under the
    default ``value_fmt`` must NOT be collapsed. ``value_fmt`` is a minimum:
    the directory-naming precision is widened so each scan point keeps a unique
    directory, the parameter values are unchanged, and no scan point is lost.
    """
    pyro = Pyro(gk_code="GENE")

    # 0.124 and 0.123 are distinct but round to the same ".2f" directory name.
    with pytest.warns(UserWarning) as record:
        scan = PyroScan(pyro, parameter_dict={"ky": np.array([0.124, 0.123])})

    messages = [str(w.message) for w in record]
    # Optional: allow rounding warning if it happens, but don't require it.
    allowed = (
        "Adding units",
        "Rounding collision detected",
    )
    assert all(any(a in msg for a in allowed) for msg in messages)
    # Both scan points survive, with distinct directories.
    assert len(scan.pyro_dict) == 2
    assert len(set(scan.pyro_dict.keys())) == 2


def test_duplicate_scan_points_raise():
    """
    A genuinely duplicated scan point cannot be given a unique directory at any
    precision and must raise rather than silently collapse.
    """
    pyro = Pyro(gk_code="GENE")

    with pytest.raises(ValueError, match="duplicate scan points"):
        PyroScan(pyro, parameter_dict={"ky": np.array([0.13, 0.13])})


def test_close_run_names_roundtrip(tmp_path):
    pyro = example_SCENE.main(tmp_path)

    values = np.array([0.12341, 0.12349])

    with pytest.warns(UserWarning, match="unique directory"):
        scan = PyroScan(pyro, parameter_dict={"ky": values}, base_directory=tmp_path)

    assert len(scan.pyro_dict) == len(values)

    scan.write(file_name="collision.in", base_directory=tmp_path)

    on_disk = {p.name for p in tmp_path.iterdir() if p.is_dir()}

    loaded = PyroScan(pyro, pyroscan_json=tmp_path / "pyroscan.json")

    reloaded_names = set(loaded.pyro_dict.keys())

    assert reloaded_names == on_disk
    assert len(reloaded_names) == len(values)


def test_norms_persisted_across_write_load(tmp_path):
    """
    Normalisations from the original pyro must survive a write/reload cycle.

    This covers the case where a user loads a GENE file (which carries
    normalisations), converts to TGLF, creates a PyroScan, writes it, and
    later reloads it with ``load_base_pyro=True``.  The TGLF input file
    alone cannot store normalisations, so they must be saved separately
    in ``pyroscan_norms.json``.
    """
    # Load a GENE input file that carries normalisations
    gene_file = template_dir / "input_wunits.gene"
    pyro = Pyro(gk_file=gene_file, gk_code="GENE")

    # Convert to TGLF — norms are retained in-memory but TGLF can't store them
    pyro.convert_gk_code("TGLF")

    # Grab the original reference values *before* writing
    orig_refs = pyro.get_reference_values()

    # Create a PyroScan over gamma_exb (the real-world use case)
    gamma_exb_values = np.array([0.0, 0.1, 0.2, 0.3]) * pyro.numerics.gamma_exb.units
    ps = PyroScan(
        pyro,
        parameter_dict={"gamma_exb": gamma_exb_values},
        base_directory=tmp_path / "scan_norms",
    )
    ps.add_parameter_key("gamma_exb", "numerics", ["gamma_exb"])
    ps.write(file_name="input.tglf", base_directory=tmp_path / "scan_norms")

    # Reload the PyroScan from disk — no original pyro supplied
    loaded = PyroScan(
        pyroscan_json=tmp_path / "scan_norms" / "pyroscan.json",
        load_base_pyro=True,
    )

    # The reloaded base_pyro must carry the same reference values
    loaded_refs = loaded.base_pyro.get_reference_values()
    for key in orig_refs:
        if orig_refs[key] is None:
            continue
        assert np.isclose(
            orig_refs[key].magnitude, loaded_refs[key].magnitude, rtol=1e-5
        ), f"Reference value {key} differs: {orig_refs[key]} vs {loaded_refs[key]}"

    # After reload, the scan values must be applied correctly
    loaded.update_self_parameters()
    for i, (name, p) in enumerate(loaded.pyro_dict.items()):
        expected = gamma_exb_values[i].magnitude
        actual = p.numerics.gamma_exb.magnitude
        assert np.isclose(
            actual, expected, rtol=1e-5
        ), f"Run {name}: gamma_exb = {actual}, expected {expected}"


def test_norms_not_persisted_without_units(tmp_path):
    """
    When the original GENE file has no physical units, the pyroscan
    should still write and reload successfully — just without saving
    pyroscan_norms.json.
    """
    # Load a GENE input file without a &units section
    gene_file = template_dir / "input.gene"
    pyro = Pyro(gk_file=gene_file)

    # Convert to TGLF
    pyro.convert_gk_code("TGLF")

    # Create a PyroScan and write — should warn but not crash
    ps = PyroScan(
        pyro,
        parameter_dict={"ky": np.array([0.1, 0.2])},
        base_directory=tmp_path / "scan_no_norms",
    )
    with pytest.warns(UserWarning, match="Could not save normalisation"):
        ps.write(file_name="input.tglf", base_directory=tmp_path / "scan_no_norms")

    # No norms file should have been created
    norms_file = tmp_path / "scan_no_norms" / "pyroscan_norms.json"
    assert not norms_file.exists()

    # Reload should still work
    loaded = PyroScan(
        pyroscan_json=tmp_path / "scan_no_norms" / "pyroscan.json",
        load_base_pyro=True,
    )
    assert len(loaded.pyro_dict) == 2


def test_pyroscan_reload_unitless_parameter(tmp_path):
    """
    Reload a PyroScan whose parameter has no units (e.g. dimensionless kappa
    or integer ntheta). The reloaded scan must round-trip through pyroscan.json
    and load_gk_output must iterate over unitless values without crashing.
    """
    pyro = example_SCENE.main(tmp_path)

    parameter_dict = {
        "kappa": np.array([1.5, 1.6, 1.7]),
        "ntheta": np.array([16, 32]),
    }

    ps = PyroScan(pyro, parameter_dict=parameter_dict, base_directory=tmp_path)
    ps.add_parameter_key("ntheta", "numerics", ["ntheta"])
    ps.write(file_name="unitless.in", base_directory=tmp_path)

    loaded = PyroScan(ps.base_pyro, pyroscan_json=tmp_path / "pyroscan.json")

    assert set(loaded.parameter_dict) == set(parameter_dict)
    for key, expected in parameter_dict.items():
        actual = loaded.parameter_dict[key]
        assert not hasattr(actual, "units"), f"{key} unexpectedly gained units"
        np.testing.assert_allclose(np.asarray(actual), expected)

    # load_gk_output once iterated parameter_dict values assuming each had
    # .magnitude, which crashed for unitless parameters. Without real output
    # files a FileNotFoundError is acceptable here; only AttributeError on
    # .magnitude indicates the unit-handling bug.
    with pytest.raises(FileNotFoundError):
        loaded.load_gk_output()


def test_apply_func(tmp_path):
    pyro = example_SCENE.main(tmp_path)

    parameter_dict = {"aln": [1.0, 2.0, 3.0]}

    pyro_scan = PyroScan(pyro, parameter_dict=parameter_dict)

    pyro_scan.add_parameter_key("aln", "local_species", ["electron", "inverse_ln"])

    def maintain_quasineutrality(pyro):
        for species in pyro.local_species.names:
            if species != "electron":
                pyro.local_species[species].inverse_ln = (
                    pyro.local_species.electron.inverse_ln
                )

    parameter_kwargs = {}
    pyro_scan.add_parameter_func("aln", maintain_quasineutrality, parameter_kwargs)

    # Add function to pyro
    pyro_scan.write(file_name="test_pyroscan_func.input", base_directory=tmp_path)

    for pyro in pyro_scan.pyro_dict.values():
        for species in pyro.local_species.names:
            assert (
                pyro.local_species.electron.inverse_ln
                == pyro.local_species[species].inverse_ln
            )


def test_parameter_func_not_applied_twice(tmp_path):
    pyro = example_SCENE.main(tmp_path)

    parameter_dict = {"alt": [1.0]}

    pyro_scan = PyroScan(pyro, parameter_dict=parameter_dict)
    pyro_scan.add_parameter_key("alt", "local_species", ["electron", "inverse_lt"])

    def increment_electron(pyro):
        pyro.local_species.electron.inverse_lt *= 2.0

    pyro_scan.add_parameter_func("alt", increment_electron, {})

    pyro_scan.write(file_name="test.input", base_directory=tmp_path)

    # Now check value
    for pyro_obj in pyro_scan.pyro_dict.values():
        val = pyro_obj.local_species.electron.inverse_lt

        assert np.isclose(val.magnitude, 2.0)


def test_pyroscan_convert_gk_code(tmp_path):
    """Converting a scan writes the new code's files into each run directory."""
    pyro = Pyro(gk_file=template_dir / "input.gs2")
    scan = PyroScan(
        pyro,
        parameter_dict={"kappa": [1.5, 2.0]},
        base_directory=tmp_path / "gs2",
    )

    scan.convert_gk_code("TGLF")
    assert scan.file_name == "input.tglf"
    for name, run in scan.pyro_dict.items():
        assert run.gk_file == tmp_path / "gs2" / name / "input.tglf"

    scan.write(base_directory=tmp_path / "tglf")
    for name in scan.pyro_dict:
        run = Pyro(gk_file=tmp_path / "tglf" / name / "input.tglf", gk_code="TGLF")
        assert run.gk_code == "TGLF"


# Linear outputs with phi, apar and bpar; GX's has more than one ky
ELECTROMAGNETIC_RUNS = [
    ("STELLA_linear", "stella.in"),
    ("GX_linear", "gx.in"),
]


def _electromagnetic_scan(tmp_path, template, file_name):
    """A two-point kappa scan whose runs are copies of an electromagnetic run."""
    pyro = Pyro(gk_file=template_dir / "outputs" / template / file_name)
    kappa = float(pyro.local_geometry.kappa)
    scan = PyroScan(
        pyro,
        parameter_dict={"kappa": [kappa, kappa + 0.1]},
        base_directory=tmp_path,
        file_name=file_name,
    )
    for name in scan.pyro_dict:
        shutil.copytree(
            template_dir / "outputs" / template, tmp_path / name, dirs_exist_ok=True
        )
    return scan, pyro


@pytest.mark.parametrize("template, file_name", ELECTROMAGNETIC_RUNS)
def test_pyroscan_fields_keep_kx_and_ky(tmp_path, template, file_name):
    scan, pyro = _electromagnetic_scan(tmp_path, template, file_name)
    scan.load_gk_output(time_mode="trace", sum_ky=False, sum_kx=False)
    data = scan.gk_output.data

    pyro.load_gk_output()
    for field in ("phi", "apar", "bpar"):
        assert data[field].dims == ("kappa", "theta", "kx", "ky", "time")
    assert data.sizes["kx"] == pyro.gk_output.data.sizes["kx"]
    assert data.sizes["ky"] == pyro.gk_output.data.sizes["ky"]

    # Eigenfunctions mirror the fields
    assert data["eigenfunctions"].dims == (
        "kappa",
        "field",
        "theta",
        "kx",
        "ky",
        "time",
    )


@pytest.mark.parametrize("template, file_name", ELECTROMAGNETIC_RUNS)
def test_pyroscan_fields_summed_like_eigenfunctions(tmp_path, template, file_name):
    scan, _ = _electromagnetic_scan(tmp_path, template, file_name)

    # ky summed, kx kept
    scan.load_gk_output(time_mode="trace", sum_ky=True)
    data = scan.gk_output.data
    for field in ("phi", "apar", "bpar"):
        assert data[field].dims == ("kappa", "theta", "kx", "time")
    assert data["eigenfunctions"].dims == ("kappa", "field", "theta", "kx", "time")

    scan.load_gk_output(time_mode="trace", sum_ky=True, sum_kx=True)
    data = scan.gk_output.data
    for field in ("phi", "apar", "bpar"):
        assert data[field].dims == ("kappa", "theta", "time")
    assert data["eigenfunctions"].dims == ("kappa", "field", "theta", "time")


@pytest.mark.parametrize(
    " json_dir, zip_path",
    [
        (
            "CGYRO_nonlinear_scan",
            template_dir
            / "outputs"
            / "CGYRO_nonlinear_scan"
            / "pyroscan_nonlinear.zip",
        ),
    ],
)
def test_pyroscan_nonlinear_field_spectrum(json_dir, zip_path, nonlinear_tmp_path):
    """
    sum_ky / sum_kx should gate the reduction of the ky and kx dimensions
    when loading fields for a nonlinear scan. With both flags False the full
    (kx, ky) spectrum must be preserved; with both True the field collapses
    to a single value per (scan_coord, theta, time).
    """
    json_path = nonlinear_tmp_path / json_dir / "spectrum"
    shutil.unpack_archive(zip_path, json_path)
    pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)

    pyro_scan.load_gk_output(
        load_fields=True, time_mode="trace", sum_ky=False, sum_kx=False
    )
    phi_full = pyro_scan.gk_output.data["phi"]
    assert "kx" in phi_full.dims
    assert "ky" in phi_full.dims
    assert phi_full.sizes["kx"] > 1
    assert phi_full.sizes["ky"] > 1

    pyro_scan.load_gk_output(
        load_fields=True, time_mode="trace", sum_ky=True, sum_kx=False
    )
    phi_sum_ky = pyro_scan.gk_output.data["phi"]
    assert "kx" in phi_sum_ky.dims
    assert "ky" not in phi_sum_ky.dims

    pyro_scan.load_gk_output(
        load_fields=True, time_mode="trace", sum_ky=True, sum_kx=True
    )
    phi_sum_both = pyro_scan.gk_output.data["phi"]
    assert "kx" not in phi_sum_both.dims
    assert "ky" not in phi_sum_both.dims


def test_pyroscan_linear_time_mode():
    json_path = template_dir / "outputs" / "CGYRO_linear_scan"
    pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)

    for mode in ("average", "last"):
        pyro_scan.load_gk_output(time_mode=mode)
        assert "time" not in pyro_scan.gk_output.data["growth_rate"].dims

    with pytest.raises(ValueError, match="time_mode"):
        pyro_scan.load_gk_output(time_mode="mean")


@pytest.mark.parametrize("template, file_name", ELECTROMAGNETIC_RUNS)
def test_pyroscan_linear_time_trace(tmp_path, template, file_name):
    """
    "trace" keeps the time series. The runs here share a time grid; runs whose
    time grids differ need ragged-grid stacking to be combined.
    """
    scan, _ = _electromagnetic_scan(tmp_path, template, file_name)
    scan.load_gk_output(time_mode="trace")
    data = scan.gk_output.data
    for name in ("growth_rate", "mode_frequency", "heat", "phi", "eigenfunctions"):
        assert "time" in data[name].dims

    # By default, linear eigenvalues are averaged but fields and eigenfunctions
    # are the final time slice, complex and never squared
    full = data
    scan.load_gk_output()
    data = scan.gk_output.data
    for name in ("phi", "apar", "bpar", "eigenfunctions"):
        assert "time" not in data[name].dims
        assert np.iscomplexobj(data[name].data.magnitude)
        last = full[name].isel(time=-1).data.magnitude
        assert np.allclose(data[name].data.magnitude, last, equal_nan=True)
    assert not any(name.endswith("_squared") for name in data.data_vars)
    for name in ("growth_rate", "growth_rate_tolerance", "mode_frequency_tolerance"):
        assert "time" not in data[name].dims


@pytest.mark.parametrize("n_bad", [1, 10])
def test_overflowed_run_has_nan_growth_rate(tmp_path, n_bad):
    """
    Fields that become NaN, before or inside the averaging window, must give a
    NaN growth rate: 0 reads as stable. The decaying run beside it is unaffected.
    """
    scan, _ = _electromagnetic_scan(tmp_path, "GS2_linear", "gs2.in")
    decaying, overflowed = (tmp_path / name / "gs2.out.nc" for name in scan.pyro_dict)
    with xr.open_dataset(decaying) as raw:
        raw = raw.load()
    raw["phi_t"] = raw["phi_t"] * np.exp(-2.0 * raw["t"])
    raw.to_netcdf(decaying)
    raw["phi_t"][-n_bad:] = np.nan
    raw.to_netcdf(overflowed)

    scan.load_gk_output()
    data = scan.gk_output.data.squeeze()
    for name in ("growth_rate", "mode_frequency", "growth_rate_tolerance"):
        assert np.isfinite(data[name].isel(kappa=0).data.magnitude)
        assert np.isnan(data[name].isel(kappa=1).data.magnitude)
    assert data["growth_rate"].isel(kappa=0).data.magnitude < 0


# ---------------------------------------------------------------------------
# Stacking runs whose grids differ
# ---------------------------------------------------------------------------
def _stack(*runs, dims=("theta",)):
    """Stack one quantity from runs given as {dim: values} coordinate dicts."""
    import xarray as xr

    from pyrokinetics.pyroscan import add_quantity

    arrays = []
    for coords in runs:
        shape = tuple(len(coords[d]) if d in coords else coords["_len"] for d in dims)
        data = np.arange(np.prod(shape), dtype=float).reshape(shape) + 1.0
        arrays.append(
            xr.DataArray(
                data * units.meter,
                dims=dims,
                coords={d: v for d, v in coords.items() if d in dims},
            )
        )
    scan_coords = {"kappa": np.arange(len(runs), dtype=float)}
    ds = add_quantity(
        xr.Dataset(coords=scan_coords), "q", arrays, (len(runs),), scan_coords
    )
    return ds["q"], arrays


def test_stack_runs_on_one_grid_unchanged():
    theta = np.linspace(-np.pi, np.pi, 5)
    q, arrays = _stack({"theta": theta}, {"theta": theta})
    assert q.dims == ("kappa", "theta")
    assert np.array_equal(q["theta"].values, theta)
    assert not np.isnan(q.data.magnitude).any()


def test_stack_runs_per_run_theta_keeps_each_grid():
    """GS2 theta depends on geometry: no union axis, each run keeps its grid."""
    coarse = np.linspace(-np.pi, np.pi, 3)
    fine = np.linspace(-np.pi, np.pi, 5)
    q, arrays = _stack({"theta": coarse}, {"theta": fine})

    assert q.sizes["theta"] == 5
    assert "theta" not in q.indexes
    assert q["run_theta"].dims == ("kappa", "theta")
    assert np.allclose(q["run_theta"].isel(kappa=0).values[:3], coarse)
    assert np.isnan(q["run_theta"].isel(kappa=0).values[3:]).all()
    assert np.allclose(q["run_theta"].isel(kappa=1).values, fine)
    assert q.data.units == units.meter

    assert np.allclose(q.isel(kappa=0).data.magnitude[:3], arrays[0].data.magnitude)
    assert np.isnan(q.isel(kappa=0).data.magnitude[3:]).all()
    assert np.allclose(q.isel(kappa=1).data.magnitude, arrays[1].data.magnitude)


def test_tail_keeps_complex_values_over_last_fraction():
    import xarray as xr

    from pyrokinetics.pyroscan import reduce_time

    time = np.linspace(0.0, 10.0, 11)
    da = xr.DataArray(np.exp(1j * time), dims="time", coords={"time": time})
    tail = reduce_time(da, time_mode="tail", tolerance_time_range=0.8)
    assert np.allclose(tail["time"].values, [8.0, 9.0, 10.0])
    assert np.allclose(tail.values, np.exp(1j * tail["time"].values))

    last_two = reduce_time(
        da, time_mode="tail", tolerance_time_range=0.8, tail_max_points=2
    )
    assert np.allclose(last_two["time"].values, [9.0, 10.0])


def test_stack_runs_same_shape_different_values_are_aligned():
    """kx in a theta0 scan: same length, different values."""
    q, _ = _stack({"kx": [0.0, 0.1]}, {"kx": [0.0, 0.2]}, dims=("kx",))
    assert np.allclose(q["kx"].values, [0.0, 0.1, 0.2])
    assert np.isnan(q.sel(kappa=0, kx=0.2).data.magnitude)
    assert np.isnan(q.sel(kappa=1, kx=0.1).data.magnitude)


def test_stack_runs_matches_values_to_a_tolerance():
    third = 1.0 / 3.0
    q, _ = _stack({"theta": [0.0, third]}, {"theta": [0.0, third * (1 + 1e-12)]})
    assert q.sizes["theta"] == 2
    assert not np.isnan(q.data.magnitude).any()


def test_stack_runs_pads_dimension_without_coordinate():
    """TGLF runs at NMODES=2 and 4: a mode index with no coordinate."""
    q, _ = _stack({"_len": 2}, {"_len": 4}, dims=("mode",))
    assert q.sizes["mode"] == 4
    assert np.isnan(q.isel(kappa=0, mode=[2, 3]).data.magnitude).all()
    assert not np.isnan(q.isel(kappa=1).data.magnitude).any()


def test_integrate_over_valid_range():
    """
    Each run is integrated exactly over its own points: a coarser grid leaves
    gaps inside the merged axis, and a shorter range leaves NaN at its ends.
    Neither may change the integral, and nothing may be extrapolated.
    """
    import xarray as xr
    from scipy.integrate import trapezoid

    from pyrokinetics.pyroscan import add_quantity, integrate_over_valid_range

    grids = [
        np.linspace(-np.pi, np.pi, 5),  # coarse: gaps on the merged axis
        np.linspace(-np.pi, np.pi, 9),
        np.linspace(-3 * np.pi, 3 * np.pi, 13),  # longer range
        np.linspace(-np.pi / 2, np.pi / 2, 3),  # shorter range: NaN at the ends
    ]
    arrays = [
        xr.DataArray(
            (np.cos(theta) + 2.0) * units.meter, dims="theta", coords={"theta": theta}
        )
        for theta in grids
    ]
    scan_coords = {"kappa": np.arange(len(grids), dtype=float)}
    q = add_quantity(
        xr.Dataset(coords=scan_coords), "q", arrays, (len(grids),), scan_coords
    )["q"]

    integral = integrate_over_valid_range(q, "theta")
    for i, array in enumerate(arrays):
        expected = trapezoid(array.data.magnitude, array["theta"].values)
        assert np.isclose(integral.isel(kappa=i).data.magnitude, expected)
    assert integral.data.units == units.meter

    # A run with no values at all integrates to NaN, not 0
    empty = q.where(q["kappa"] != 0)
    assert np.isnan(
        integrate_over_valid_range(empty, "theta").isel(kappa=0).data.magnitude
    )


def test_run_field_restores_each_runs_grid():
    """run_field gives one run back on its own theta, padding dropped."""
    from pyrokinetics.pyroscan import PyroScanGKOutput

    coarse = np.linspace(-np.pi, np.pi, 3)
    fine = np.linspace(-np.pi, np.pi, 5)
    q, arrays = _stack({"theta": coarse}, {"theta": fine})
    output = PyroScanGKOutput(q.to_dataset())

    for kappa, array in enumerate(arrays):
        run = output.run_field("q", kappa=kappa)
        assert run.dims == ("theta",)
        assert "run_theta" not in run.coords
        assert np.allclose(run["theta"].values, array["theta"].values)
        assert np.allclose(run.data.magnitude, array.data.magnitude)

    with pytest.raises(ValueError, match="single run"):
        output.run_field("q")
