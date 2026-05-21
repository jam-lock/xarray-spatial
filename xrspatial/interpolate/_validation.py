"""Shared input validation for interpolation functions."""

from __future__ import annotations

import numpy as np

from xrspatial.utils import _validate_raster


def validate_points(x, y, z, *, func_name):
    """Coerce *x*, *y*, *z* to float64 1-D arrays and drop NaN rows.

    Returns
    -------
    x, y, z : numpy.ndarray
        Cleaned float64 arrays with NaN/inf rows removed.

    Raises
    ------
    ValueError
        If lengths don't match or no valid points remain.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    z = np.asarray(z, dtype=np.float64).ravel()

    if not (x.shape[0] == y.shape[0] == z.shape[0]):
        raise ValueError(
            f"{func_name}(): x, y, z must have the same length, "
            f"got {x.shape[0]}, {y.shape[0]}, {z.shape[0]}"
        )

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[valid], y[valid], z[valid]

    if len(x) == 0:
        raise ValueError(
            f"{func_name}(): no valid (non-NaN) points remain after filtering"
        )

    return x, y, z


def _build_output_attrs(template_attrs, fill_value):
    """Return output attrs derived from *template_attrs* and *fill_value*.

    The interpolation functions reuse the input ``template`` only as a
    grid donor: the output is always a ``float64`` raster, never the
    template's dtype.  Copying ``template.attrs`` wholesale therefore
    leaks the template's nodata sentinel (often an integer like
    ``-9999`` for an integer DEM) onto a float surface where it no
    longer matches the actual no-data value the interpolator emits.
    Downstream code that reads ``result.attrs['nodatavals']`` or
    ``result.attrs['_FillValue']`` for masking would then get the wrong
    sentinel.

    This helper preserves spatial-reference attrs (``crs``, ``res``,
    ``transform``, etc.), strips inherited nodata keys, and re-emits a
    consistent triplet keyed off *fill_value* so chained pipelines can
    mask the interpolation output correctly.  Mirrors the rasterize()
    fix (#2018).

    Parameters
    ----------
    template_attrs : Mapping
        ``template.attrs`` from the user-supplied grid donor.
    fill_value : float
        The sentinel value used for pixels with no contribution
        (IDW's ``fill_value`` parameter, or ``np.nan`` for kriging
        and spline which evaluate everywhere).

    Returns
    -------
    dict
        New attrs dict suitable for ``xr.DataArray(..., attrs=...)``.
    """
    out_attrs = dict(template_attrs) if template_attrs else {}
    for key in ('nodata', '_FillValue', 'nodatavals'):
        out_attrs.pop(key, None)

    try:
        fill_as_float = float(fill_value)
        fill_is_nan = np.isnan(fill_as_float)
    except (TypeError, ValueError):
        fill_is_nan = False

    if not fill_is_nan:
        out_attrs['nodata'] = fill_value
        out_attrs['_FillValue'] = fill_value
        out_attrs['nodatavals'] = (fill_value,)

    return out_attrs


def extract_grid_coords(template, *, func_name):
    """Extract 1-D coordinate vectors from a 2-D template DataArray.

    Returns
    -------
    x_grid, y_grid : numpy.ndarray
        Float64 coordinate arrays for the last two dims.
    """
    _validate_raster(template, func_name=func_name, name='template')

    y_dim = template.dims[-2]
    x_dim = template.dims[-1]

    y_grid = np.asarray(template.coords[y_dim].values, dtype=np.float64)
    x_grid = np.asarray(template.coords[x_dim].values, dtype=np.float64)

    return x_grid, y_grid
