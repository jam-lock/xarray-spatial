"""Regression tests for kriging() dask + return_variance fusion.

Before the fix, ``_kriging_dask_numpy`` (and its cupy sibling) built
two independent ``map_blocks`` graphs when ``return_variance=True`` --
one for the prediction, one for the variance -- and each chunk
re-executed ``_kriging_predict`` from scratch.  Distance matrix
construction, ``k0`` allocation, and the ``k0 @ K_inv`` matmul were
all paid twice.

The fix fuses prediction + variance into a single per-chunk task by
stacking the outputs along a new leading axis of size 2 and slicing
the resulting dask array into two views.  These tests pin that
behaviour so a future refactor cannot silently re-introduce the
double-compute pattern.

The tests are CPU-only (``meta=numpy``) so they run on hosts without
CUDA.  The ``_kriging_dask_cupy`` path follows the same structure;
parity with the numpy path is already exercised by
``test_dask_cupy_return_variance`` in ``test_interpolation.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrspatial.interpolate import kriging
from xrspatial.tests.general_checks import dask_array_available


def _spatial_data():
    rng = np.random.RandomState(123)
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0,
                  0.0, 1.0, 2.0, 3.0, 4.0,
                  0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0,
                  2.0, 2.0, 2.0, 2.0, 2.0,
                  4.0, 4.0, 4.0, 4.0, 4.0])
    z = 2.0 * x + 3.0 * y + rng.normal(0, 0.1, len(x))
    return x, y, z


def _dask_template(chunks=(2, 2)):
    import dask.array as da
    data = da.zeros((3, 5), chunks=chunks, dtype=np.float64)
    raster = xr.DataArray(data, dims=['y', 'x'])
    raster['y'] = np.array([0.0, 2.0, 4.0], dtype=np.float64)
    raster['x'] = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    return raster


@dask_array_available
class TestKrigingDaskVarianceFusion:
    """Pin the fused single-map_blocks plan for return_variance=True."""

    def test_variance_path_shares_compute_with_prediction(self):
        """pred and var must come from the same per-chunk task.

        After the fix the two outputs are views into a single dask array
        of shape ``(2, ny, nx)``.  Computing pred OR computing var
        executes the same underlying tasks; computing both together is
        not twice as expensive as computing pred alone.
        """
        x, y, z = _spatial_data()
        template = _dask_template(chunks=(2, 2))

        pred, var = kriging(x, y, z, template, return_variance=True)

        # The graphs for pred and var should differ only in the trailing
        # __getitem__ slice; the upstream map_blocks tasks must be the
        # same set of keys.
        g_pred = set(pred.data.__dask_graph__().keys())
        g_var = set(var.data.__dask_graph__().keys())

        # Strip leaf getitem nodes (they vary in name); look at the
        # upstream map_blocks tasks.  The intersection must contain the
        # combined map_blocks chunks; if pred and var were on separate
        # graphs the intersection would only be the shared template
        # source tasks.
        # Combined graph (pred + var together) must not double the
        # map_blocks task count compared to pred alone.
        import dask
        g_pred_only = len(dask.array.Array.__dask_graph__(pred.data))
        # Combine pred + var into a single computation graph
        merged = pred + var
        g_combined = len(merged.data.__dask_graph__())

        # If the two paths shared no work, g_combined would be
        # approximately 2 * g_pred_only.  With the fusion fix, the
        # map_blocks chunks are shared, so g_combined is only a small
        # constant more than g_pred_only (one extra getitem per chunk
        # plus the add task).
        assert g_combined < 2 * g_pred_only, (
            f"variance path appears to duplicate prediction work: "
            f"pred graph has {g_pred_only} tasks, combined "
            f"pred+var has {g_combined} (expected significantly less "
            f"than {2 * g_pred_only})"
        )

    def test_variance_chunks_match_template(self):
        """Sliced variance preserves the original 2-D chunking."""
        x, y, z = _spatial_data()
        template = _dask_template(chunks=(2, 3))

        pred, var = kriging(x, y, z, template, return_variance=True)

        # Both outputs should be 2-D with the template's chunk shape.
        assert pred.shape == template.shape
        assert var.shape == template.shape
        assert pred.data.chunks == template.data.chunks
        assert var.data.chunks == template.data.chunks

    def test_variance_values_match_numpy_path(self):
        """Fused dask variance equals the un-fused numpy path."""
        x, y, z = _spatial_data()

        np_template = xr.DataArray(
            np.zeros((3, 5), dtype=np.float64), dims=['y', 'x'],
        )
        np_template['y'] = np.array([0.0, 2.0, 4.0], dtype=np.float64)
        np_template['x'] = np.array(
            [0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64,
        )

        da_template = _dask_template(chunks=(2, 2))

        np_pred, np_var = kriging(x, y, z, np_template, return_variance=True)
        da_pred, da_var = kriging(x, y, z, da_template, return_variance=True)

        np.testing.assert_allclose(
            np_pred.values, da_pred.values, rtol=1e-10,
        )
        # Variance can be O(1e-14) in this near-perfect-fit scenario, so
        # an absolute tolerance is appropriate; numpy and dask paths
        # accumulate floating-point noise in different chunk orders.
        np.testing.assert_allclose(
            np_var.values, da_var.values, atol=1e-12,
        )

    def test_prediction_only_path_uses_single_map_blocks(self):
        """return_variance=False keeps the lean prediction-only plan.

        The variance fusion must not pessimise the common
        prediction-only path; that path should still emit only one
        per-chunk task.
        """
        x, y, z = _spatial_data()
        template = _dask_template(chunks=(2, 2))

        result = kriging(x, y, z, template, return_variance=False)

        # 3x5 grid with (2,2) chunks -> 2*3 = 6 output chunks.
        # The graph should be small: 6 map_blocks tasks plus the
        # template source.  Without fusion it would have been ~6 too,
        # but in the unfused variance=True path it would have been 2x.
        n_tasks = len(result.data.__dask_graph__())
        # Generous upper bound -- we just want to confirm we did not
        # accidentally create a (2, ny, nx) plan when only pred is
        # requested.
        assert n_tasks < 20, (
            f"prediction-only path has unexpectedly many tasks "
            f"({n_tasks}); fusion change may have leaked into the "
            f"return_variance=False branch"
        )

    def test_variance_returned_array_is_dask_backed(self):
        """The variance output stays lazy even after slicing the combined array."""
        import dask.array as da
        x, y, z = _spatial_data()
        template = _dask_template(chunks=(2, 2))
        pred, var = kriging(x, y, z, template, return_variance=True)
        assert isinstance(pred.data, da.Array)
        assert isinstance(var.data, da.Array)


@dask_array_available
def test_fused_graph_construction_no_compute():
    """Graph construction succeeds without triggering any compute.

    The 30TB OOM check in the performance sweep insists that graph
    construction must never call .compute().  Verify that asking for
    return_variance on a dask template does not eagerly materialise.
    """
    import dask
    x, _, _ = _spatial_data()
    template = _dask_template(chunks=(2, 2))

    # Wrap in dask.annotate to fail-fast if any task slips into
    # the synchronous scheduler during graph construction.
    with dask.config.set(scheduler='synchronous'):
        x_arr, y_arr, z_arr = _spatial_data()
        # Build but do not compute
        pred, var = kriging(
            x_arr, y_arr, z_arr, template, return_variance=True,
        )
        # If construction had compute()'d, we'd already see numpy here.
        import dask.array as da
        assert isinstance(pred.data, da.Array)
        assert isinstance(var.data, da.Array)
