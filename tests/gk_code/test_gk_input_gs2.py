import sys
from pathlib import Path
from typing import Dict, Optional

import f90nml
import numpy as np
import pytest

from pyrokinetics import Pyro, template_dir
from pyrokinetics.gk_code import (
    GKInputCGYRO,
    GKInputGS2,
    GKInputTGLF,
    GKOutputReaderGS2,
)
from pyrokinetics.local_geometry import LocalGeometryMiller
from pyrokinetics.local_species import LocalSpecies
from pyrokinetics.numerics import Numerics

docs_dir = Path(__file__).parent.parent.parent / "docs"
sys.path.append(str(docs_dir))
from examples import example_JETTO  # noqa

template_file = template_dir / "input.gs2"


@pytest.fixture
def default_gs2():
    return GKInputGS2()


@pytest.fixture
def gs2():
    return GKInputGS2(template_file)


def modified_gs2_input(replacements: Dict[str, Optional[Dict[str, Optional[str]]]]):
    """Return a GS2 input file based on the template file, but with
    updated keys/namelists from replacements. Keys that are `None` will be deleted
    """

    input_file = f90nml.read(template_file)

    for namelist, keys in replacements.items():
        if namelist not in input_file:
            if keys is None:
                continue
            input_file[namelist] = {}

        if keys is None:
            del input_file[namelist]
            continue

        for key, value in keys.items():
            if value is None:
                try:
                    del input_file[namelist][key]
                except KeyError:
                    continue
            else:
                input_file[namelist][key] = value

    return GKInputGS2.from_str(str(input_file))


def test_read(gs2):
    """Ensure a gs2 file can be read, and that the 'data' attribute is set"""
    params = ["theta_grid_parameters", "theta_grid_eik_knobs", "kt_grids_knobs"]
    assert np.all(np.isin(params, list(gs2.data)))


def test_read_str():
    """Ensure a gs2 file can be read as a string, and that the 'data' attribute is set"""
    params = ["theta_grid_parameters", "theta_grid_eik_knobs", "kt_grids_knobs"]
    with open(template_file, "r") as f:
        gs2 = GKInputGS2.from_str(f.read())
        assert np.all(np.isin(params, list(gs2.data)))


def test_verify_file_type(gs2):
    """Ensure that 'verify_file_type' does not raise exception on GS2 file"""
    gs2.verify_file_type(template_file)


@pytest.mark.parametrize(
    "filename", ["input.cgyro", "input.gene", "transp.cdf", "helloworld"]
)
def test_verify_file_type_bad_inputs(gs2, filename):
    """Ensure that 'verify' raises exception on non-GS2 file"""
    with pytest.raises(Exception):
        gs2.verify_file_type(template_dir / filename)


def test_is_nonlinear(gs2):
    """Expect template file to be linear. Modify it so that it is nonlinear."""
    assert gs2.is_linear()
    assert not gs2.is_nonlinear()
    gs2.data["kt_grids_knobs"]["grid_option"] = "box"
    assert gs2.is_linear()
    assert not gs2.is_nonlinear()
    gs2.data["nonlinear_terms_knobs"] = {"nonlinear_mode": "on"}
    assert not gs2.is_linear()
    assert gs2.is_nonlinear()


def test_add_flags(gs2):
    gs2.add_flags({"foo": {"bar": "baz"}})
    assert gs2.data["foo"]["bar"] == "baz"


def test_add_flags_rejects_ungrouped(gs2):
    n_groups = len(gs2.data)
    with pytest.raises(TypeError):
        gs2.add_flags({"new_group": {"foo": 1}, "delt": 0.1})
    assert len(gs2.data) == n_groups


def test_add_flags_case_insensitive(gs2):
    n_groups = len(gs2.data)
    gs2.add_flags({"KNOBS": {"DELT": 0.1}})
    assert len(gs2.data) == n_groups
    assert gs2.data["knobs"]["delt"] == 0.1


def test_get_local_geometry(gs2):
    # TODO test it has the correct values
    local_geometry = gs2.get_local_geometry()
    assert isinstance(local_geometry, LocalGeometryMiller)


def test_get_local_species(gs2):
    local_species = gs2.get_local_species()
    assert isinstance(local_species, LocalSpecies)
    assert local_species.nspec == 2
    # TODO test it has the correct values
    assert local_species["electron"]
    assert local_species["ion1"]


def test_get_numerics(gs2):
    # TODO test it has the correct values
    numerics = gs2.get_numerics()
    assert isinstance(numerics, Numerics)


def test_write(tmp_path, gs2):
    """Ensure a gs2 file can be written, and that no info is lost in the process"""
    # Get template data
    local_geometry = gs2.get_local_geometry()
    local_species = gs2.get_local_species()
    numerics = gs2.get_numerics()
    # Set output path
    filename = tmp_path / "input.in"
    # Write out a new input file
    gs2_writer = GKInputGS2()
    gs2_writer.set(local_geometry, local_species, numerics)
    gs2_writer.write(filename)
    # Ensure a new file exists
    assert Path(filename).exists()
    # Ensure it is a valid file
    GKInputGS2().verify_file_type(filename)
    gs2_reader = GKInputGS2(filename)
    new_local_geometry = gs2_reader.get_local_geometry()
    assert local_geometry.shat == new_local_geometry.shat
    new_local_species = gs2_reader.get_local_species()
    assert local_species.nspec == new_local_species.nspec
    new_numerics = gs2_reader.get_numerics()
    assert numerics.delta_time == new_numerics.delta_time


def test_gs2_linear_box(tmp_path):
    replacements = {
        "kt_grids_knobs": {"grid_option": "box"},
        "kt_grids_box_parameters": {"ny": 12, "y0": 2, "nx": 8, "jtwist": 8},
    }
    gs2 = modified_gs2_input(replacements)

    numerics = gs2.get_numerics()
    shat = gs2.get_local_geometry().shat
    jtwist = 8
    assert numerics.nkx == 5
    assert numerics.nky == 4
    assert np.isclose(numerics.ky.m, 1 / 2)
    assert np.isclose(numerics.kx, 2 * np.pi * numerics.ky * shat / jtwist)


def test_gs2_linear_box_no_jtwist(tmp_path):
    replacements = {
        "kt_grids_knobs": {"grid_option": "box"},
        "kt_grids_box_parameters": {"ny": 12, "y0": 2, "nx": 8},
    }
    gs2 = modified_gs2_input(replacements)

    numerics = gs2.get_numerics()
    assert numerics.nkx == 5
    assert numerics.nky == 4
    assert np.isclose(numerics.ky.m, 1 / 2)
    shat = gs2.get_local_geometry().shat
    jtwist = 2 * np.pi * shat
    expected_kx = numerics.ky * jtwist / int(jtwist)
    assert np.isclose(numerics.kx, expected_kx)


def test_gs2_linear_range(tmp_path):
    replacements = {
        "kt_grids_knobs": {"grid_option": "range"},
        "kt_grids_range_parameters": {"naky": 12, "aky_min": 2, "aky_max": 8},
    }
    gs2 = modified_gs2_input(replacements)

    numerics = gs2.get_numerics()
    assert numerics.nkx == 1
    assert numerics.nky == 12
    expected_ky = np.linspace(2, 8, 12)
    assert np.allclose(numerics.ky.m, expected_ky)


def test_gs2_linear_missing_ngauss(tmp_path):
    replacements = {"le_grids_knobs": {"ngauss": None}}
    gs2 = modified_gs2_input(replacements)
    numerics = gs2.get_numerics()

    assert numerics.npitch == 10


def test_gs2_linear_nesubsuper(tmp_path):
    replacements = {"le_grids_knobs": {"nesub": 11, "nesuper": 15, "negrid": None}}
    gs2 = modified_gs2_input(replacements)
    numerics = gs2.get_numerics()

    assert numerics.nenergy == 26


def test_gs2_negrid_wins_over_nesubsuper(tmp_path):
    # GS2 le_grids.f90: a set negrid overrides nesub/nesuper, so add_flags(negrid) must persist
    replacements = {"le_grids_knobs": {"nesub": 11, "nesuper": 15, "negrid": 16}}
    gs2 = modified_gs2_input(replacements)
    assert gs2.get_numerics().nenergy == 16


def test_gs2_invalid_nonlinear(tmp_path):
    replacements = {
        "nonlinear_terms_knobs": {"nonlinear_mode": "on"},
        "kt_grids_knobs": {"grid_option": "box"},
        "knobs": {"wstar_units": True},
    }
    with pytest.raises(RuntimeError):
        modified_gs2_input(replacements)


def test_gs2_valid_nonlinear_with_wstart_units(tmp_path):
    replacements = {
        "nonlinear_terms_knobs": {"nonlinear_mode": "on"},
        "kt_grids_knobs": {"grid_option": "box"},
        "knobs": {"wstar_units": False},
    }

    gs2 = modified_gs2_input(replacements)
    assert gs2.is_nonlinear()


def test_drop_species(tmp_path):
    pyro = example_JETTO.main(tmp_path)
    pyro.gk_code = "GS2"

    n_species = pyro.local_species.nspec
    stored_species = len(
        [key for key in pyro.gk_input.data.keys() if "species_parameters_" in key]
    )
    assert stored_species == n_species

    pyro.local_species.merge_species(
        base_species="deuterium",
        merge_species=["deuterium", "impurity1"],
        keep_base_species_z=True,
        keep_base_species_mass=True,
    )

    pyro.update_gk_code()
    n_species = pyro.local_species.nspec
    stored_species = len(
        [key for key in pyro.gk_input.data.keys() if "species_parameters_" in key]
    )
    assert stored_species == n_species


@pytest.mark.parametrize("grid", ["single", "box"])
def test_gs2_n0_dropped_when_ky_set(tmp_path, grid):
    # GS2 ignores aky (single) / y0 (box) when n0 > 0, so a written ky must drop n0
    if grid == "single":
        replacements = {
            "kt_grids_single_parameters": {"n0": 40, "rhostar_single": 0.005}
        }
    else:
        replacements = {
            "kt_grids_knobs": {"grid_option": "box"},
            "kt_grids_box_parameters": {
                "ny": 12,
                "y0": 2,
                "nx": 8,
                "jtwist": 8,
                "n0": 40,
                "rhostar_box": 0.005,
            },
        }
    gs2 = modified_gs2_input(replacements)
    geometry, species, numerics = (
        gs2.get_local_geometry(),
        gs2.get_local_species(),
        gs2.get_numerics(),
    )
    ky_n0 = numerics.ky
    # n0 sets the physical ky, not aky (0.1414...) or 1/y0 (0.5)
    assert not np.isclose(ky_n0.m, 0.14142135623730953)
    assert not np.isclose(ky_n0.m, 0.5)

    # Unchanged round trip keeps the same physical ky
    gs2.set(geometry, species, numerics)
    gs2.write(tmp_path / "same.in")
    reread = GKInputGS2(tmp_path / "same.in")
    namelist = f"kt_grids_{grid}_parameters"
    assert "n0" not in reread.data[namelist]
    assert np.isclose(reread.get_numerics().ky.m, ky_n0.m)

    # A new ky is the one GS2 will run
    numerics.ky = 2.5 * ky_n0
    gs2.set(geometry, species, numerics)
    gs2.write(tmp_path / "new.in")
    reread = GKInputGS2(tmp_path / "new.in")
    assert "n0" not in reread.data[namelist]
    assert f"rhostar_{grid}" not in reread.data[namelist]
    assert np.isclose(reread.get_numerics().ky.m, 2.5 * ky_n0.m)


R_GEO_GRIDS = {
    "single": {},
    "single_n0": {"kt_grids_single_parameters": {"n0": 40, "rhostar_single": 0.005}},
    "box": {
        "kt_grids_knobs": {"grid_option": "box"},
        "kt_grids_box_parameters": {"ny": 12, "y0": 2, "nx": 8, "jtwist": 8},
    },
    "box_no_shear": {
        "kt_grids_knobs": {"grid_option": "box"},
        "kt_grids_box_parameters": {"ny": 12, "y0": 2, "nx": 8, "x0": 5.0},
        "theta_grid_eik_knobs": {"s_hat_input": 0.0},
        "theta_grid_parameters": {"shat": 0.0},
    },
}


def gs2_file_with_r_geo(path, r_geo_over_rmaj, grid="single"):
    """Bundled template (r_geo = rmaj = 3) with only r_geo and the ky grid changed"""
    nml = modified_gs2_input(R_GEO_GRIDS[grid]).data
    nml["theta_grid_parameters"]["r_geo"] = 3.0 * r_geo_over_rmaj
    nml.write(path, force=True)
    return path


@pytest.mark.parametrize("grid", ["single", "box", "box_no_shear"])
def test_gs2_wavenumbers_round_trip_when_r_geo_differs(tmp_path, grid):
    base = gs2_file_with_r_geo(tmp_path / "base.in", 1.1, grid)
    Pyro(gk_file=base).write_gk_file(tmp_path / "out.in", gk_code="GS2")
    before, after = f90nml.read(base), f90nml.read(tmp_path / "out.in")

    if grid == "single":
        aky = [f["kt_grids_single_parameters"]["aky"] for f in (before, after)]
        np.testing.assert_allclose(aky[1], aky[0])
        return
    # pyro writes y0 = -ky_min, GS2's other way to give 1 / y0
    box_before, box_after = (f["kt_grids_box_parameters"] for f in (before, after))
    np.testing.assert_allclose(-box_after["y0"], 1 / box_before["y0"])
    if grid == "box_no_shear":
        np.testing.assert_allclose(box_after["x0"], box_before["x0"])


@pytest.mark.parametrize(
    "gk_code, reader, key", [("TGLF", GKInputTGLF, "ky"), ("CGYRO", GKInputCGYRO, "KY")]
)
def test_gs2_aky_to_other_codes_independent_of_r_geo(tmp_path, gk_code, reader, key):
    # aky = n (rhoref/Lref) drhodpsi: Bref cancels, so the same aky in the same
    # equilibrium is the same mode wherever Bref is taken
    ky = []
    for ratio in (1.0, 1.1):
        pyro = Pyro(gk_file=gs2_file_with_r_geo(tmp_path / "gs2.in", ratio))
        pyro.write_gk_file(tmp_path / "out", gk_code=gk_code)
        ky.append(reader(tmp_path / "out").data[key])
    np.testing.assert_allclose(ky[1], ky[0])


def test_gs2_n0_and_aky_agree_when_r_geo_differs(tmp_path):
    # GS2 runs aky = n0 * rhostar_single * drhodpsi, with drhodpsi ~ Bref ~ 1/r_geo
    aky = []
    for ratio in (1.0, 1.1):
        base = gs2_file_with_r_geo(tmp_path / "gs2.in", ratio, "single_n0")
        Pyro(gk_file=base).write_gk_file(tmp_path / "out.in", gk_code="GS2")
        out = f90nml.read(tmp_path / "out.in")
        aky.append(out["kt_grids_single_parameters"]["aky"])
    np.testing.assert_allclose(aky[1], aky[0] / 1.1)


def test_gs2_output_ky_matches_input_when_r_geo_differs():
    path = template_dir / "outputs" / "GS2_linear" / "gs2.out.nc"
    raw_data, gk_input, _ = GKOutputReaderGS2._get_raw_data(path)
    gk_input.data["theta_grid_parameters"]["r_geo"] *= 1.1
    coords = GKOutputReaderGS2._get_coords(raw_data, gk_input, 1)
    np.testing.assert_allclose(coords["ky"], gk_input.get_numerics().ky.m, rtol=1e-6)
