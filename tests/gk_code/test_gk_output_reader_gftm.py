import shutil

import numpy as np
import pytest

from pyrokinetics import Pyro, template_dir
from pyrokinetics.local_geometry import MetricTerms


def _em_copy(tmp_path):
    """Electromagnetic GFTM_linear copy with B_unit != B0 and phi = apar = sigma"""
    d = tmp_path / "gftm"
    shutil.copytree(template_dir / "outputs" / "GFTM_linear", d)
    inp = d / "input.gftm"
    inp.write_text(
        inp.read_text()
        .replace("USE_BPER = F", "USE_BPER = T")
        .replace("USE_BPAR = F", "USE_BPAR = T")
        .replace("KAPPA_LOC = 1.0", "KAPPA_LOC = 2.5")
    )
    lines = (d / "out.gftm.wavefunction").read_text().splitlines()
    nmode, _, ntheta = (int(x) for x in lines[0].split())
    rows = np.array([[float(x) for x in line.split()] for line in lines[2:]])
    out = [f"{nmode} 3 {ntheta}", lines[1]]
    for row in rows:
        modes = row[1:].reshape(nmode, 2)
        out.append(" ".join(f"{x:.17e}" for x in [row[0], *np.tile(modes, 3).ravel()]))
    (d / "out.gftm.wavefunction").write_text("\n".join(out) + "\n")
    return inp


def test_gftm_bpar_is_sigma_times_kperp(tmp_path):
    pyro = Pyro(gk_file=_em_copy(tmp_path))
    pyro.load_gk_output()
    data = pyro.gk_output.data
    ef = np.asarray(data.eigenfunctions.isel(mode=0).pint.dequantify())
    phi, apar, bpar = ef
    theta = np.asarray(data.theta.pint.dequantify())

    # Expected k_perp rho_unit = KY * k_perp/ky, with the metric in GFTM's own
    # B_unit normalisation (where the metric's ky is GFTM's KY = (nq/r) rho_unit)
    geometry = pyro.gk_input.get_local_geometry()
    assert geometry.bunit_over_b0.m > 1.5  # so a B_unit/B0 slip would show
    th, kp = MetricTerms(geometry, ntheta=256).k_perp(ky=1.0, theta0=0.0, nperiod=5)
    k_perp = pyro.gk_input.data["ky"] * np.interp(theta, th, kp.m)

    ok = np.abs(phi) > 1e-6 * np.abs(phi).max()
    np.testing.assert_allclose(apar[ok] / phi[ok], 1.0, rtol=1e-10)
    np.testing.assert_allclose(
        bpar[ok] / phi[ok], k_perp[ok], rtol=3e-2
    )  # reader metric: 4*NXGRID points
    # k_perp grows away from the outboard midplane through magnetic shear
    assert k_perp[np.argmax(np.abs(theta))] > k_perp[np.argmin(np.abs(theta))]

    # Independent of MetricTerms.k_perp: at theta = 0 GFTM's sqrt(b0x) is qrat_geo
    # = B / (B_unit |grad r|) (gftm_geometry.f90), with B in units of B_unit
    metric = MetricTerms(geometry, ntheta=256)
    i0 = np.argmin(np.abs(metric.regulartheta))
    g_rr = metric.field_aligned_contravariant_metric("r", "r")[i0]
    qrat = metric.B_magnitude.m[i0] / np.sqrt(g_rr.m)
    j0 = np.argmin(np.abs(theta))
    assert theta[j0] == 0.0
    np.testing.assert_allclose(
        bpar[j0] / phi[j0], pyro.gk_input.data["ky"] * qrat, rtol=5e-3
    )  # reader metric: 4*NXGRID points

    # Eigenvalues are untouched by the field factor
    ref = Pyro(gk_file=template_dir / "outputs" / "GFTM_linear" / "input.gftm")
    ref.load_gk_output()
    np.testing.assert_array_equal(
        data.growth_rate.pint.dequantify().values,
        ref.gk_output.data.growth_rate.pint.dequantify().values,
    )


def test_gftm_bpar_without_bper_raises(tmp_path):
    inp = _em_copy(tmp_path)
    inp.write_text(inp.read_text().replace("USE_BPER = T", "USE_BPER = F"))
    pyro = Pyro(gk_file=inp)
    with pytest.raises(ValueError, match="USE_BPER = T"):
        pyro.load_gk_output()
