import matplotlib.pyplot as plt
import numpy as np

from pyrokinetics import template_dir
from pyrokinetics.diagnostics.extent import Extent
from pyrokinetics.pyroscan import PyroScan

json_path = template_dir / "outputs" / "CGYRO_linear_scan"
pyro_scan = PyroScan(pyroscan_json=json_path / "pyroscan.json", load_base_pyro=True)

pyro_scan.load_gk_output()

Extent(pyro_scan.gk_output)

fig, ax = plt.subplots()

np.real(pyro_scan.gk_output["phi"].isel(ky=2)).plot(ax=ax)

bounds = pyro_scan.gk_output["bounds"].isel(ky=2).pint.dequantify()
ax.axvspan(
    bounds.sel(bound="lo").item(),
    bounds.sel(bound="hi").item(),
    color="orange",
    alpha=0.3,
)
