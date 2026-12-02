"""Calculates the extent of eigenfunctions using the 95% rule."""

from numbers import Real

import numpy as np
import xarray as xr

from ..dataset_wrapper import DatasetWrapper
from ..gk_code.gk_output import GKOutput


class Extent:
    """
    Extent in ballooning angle ``theta`` of each eigenfunction.

    The extent is the width in ``theta`` holding ``fraction`` of the integral
    of ``|eigenfunction|**2``, leaving ``(1 - fraction) / 2`` in each tail.
    ``|eigenfunction|**2`` is used as it does not depend on the eigenfunction's
    complex phase. If the output holds ``eigenfunctions_squared`` (as a
    ``PyroScan`` loaded with ``time_mode="average"`` does), that is used.

    ``extent`` and ``bounds`` (the ``theta`` of each tail, along ``bound``) are
    added to ``output``.
    """

    def __init__(self, output: GKOutput, fraction: float = 0.95) -> None:
        if not isinstance(output, DatasetWrapper):
            raise TypeError("output must be a DatasetWrapper")

        if "eigenfunctions_squared" in output:
            power = output["eigenfunctions_squared"]
        elif "eigenfunctions" in output:
            power = np.abs(output["eigenfunctions"]) ** 2
        else:
            raise ValueError("output contains no eigenfunctions")

        extent, bounds = self._compute(power, fraction=fraction)

        output.data = output.data.assign(
            extent=extent,
            bounds=bounds.assign_coords(bound=["lo", "hi"]),
        )

    @staticmethod
    def _compute(power: xr.DataArray, fraction: float) -> xr.DataArray:
        if not isinstance(power, xr.DataArray):
            raise TypeError("power must be an xarray.DataArray")
        if "theta" not in power.dims:
            raise ValueError("power must have a theta dimension")
        # A scan whose runs keep their own theta grid stores it as run_theta,
        # NaN-padded; otherwise theta is the shared 1D coordinate
        if "run_theta" in power.coords:
            coordinate = power["run_theta"]
        elif "theta" in power.coords:
            coordinate = power["theta"]
        else:
            raise ValueError("power must have a theta or run_theta coordinate")
        theta_units = getattr(coordinate.data, "units", None)
        theta_units = theta_units or coordinate.attrs.get("units")
        if isinstance(theta_units, str):
            from ..units import ureg

            theta_units = ureg(theta_units).units
        theta = coordinate.copy(
            data=np.asarray(getattr(coordinate.data, "magnitude", coordinate.data))
        ).reset_coords(drop=True)
        values = theta.values
        if theta.sizes["theta"] < 2 or not np.all(
            np.nan_to_num(np.diff(values, axis=theta.get_axis_num("theta")), nan=1.0)
            > 0
        ):
            raise ValueError(
                "theta must be strictly increasing with at least two points"
            )

        if not isinstance(fraction, Real) or not np.isfinite(fraction):
            raise ValueError("fraction must be a finite real scalar")
        if not 0 < fraction < 1:
            raise ValueError("fraction must lie strictly between 0 and 1")

        power = power.copy(data=getattr(power.data, "magnitude", power.data))
        power = power.reset_coords(drop=True)
        tail = (1 - fraction) / 2
        bounds = xr.apply_ufunc(
            _bounds,
            power,
            theta,
            kwargs={"quantiles": [tail, 1 - tail]},
            input_core_dims=[["theta"], ["theta"]],
            output_core_dims=[["bound"]],
            vectorize=True,
        )
        if theta_units is not None:
            bounds = bounds.copy(data=bounds.data * theta_units)
        lo = bounds.isel(bound=0, drop=True)
        hi = bounds.isel(bound=1, drop=True)
        width = hi - lo
        result = xr.DataArray(width, attrs={"name": "extent"})
        bounds = xr.DataArray(bounds, attrs={"name": "extent"})
        return result, bounds


def _bounds(power, theta, quantiles):
    """theta at which the cumulative integral of power reaches each quantile."""
    valid = np.isfinite(power) & np.isfinite(theta)
    power, theta = power[valid], theta[valid]
    if theta.size < 2:
        return np.full(len(quantiles), np.nan)
    cdf = np.concatenate(
        ([0.0], np.cumsum(np.diff(theta) * (power[1:] + power[:-1]) / 2))
    )
    if not cdf[-1] > 0:
        return np.full(len(quantiles), np.nan)
    return np.interp(quantiles, cdf / cdf[-1], theta)
