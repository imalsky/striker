"""Interpolation helpers for the atmosphere builders, opacity tables and plots.

NumPy, except interp_columns, which also runs and traces in JAX.

    interp_columns: np.interp along the last axis of many columns at once
        (traceable with JAX arrays).
    bracket_clamped: linear-interpolation brackets, held at a grid's edges.
    bilinear: combines two bracket_clamped brackets on a 2-D table.

opacity.lookup.bracket is a different function (for the JAX opacity lookup):
it returns only the index, and the lookup clamps its weights to the edges.
"""
import jax
import jax.numpy as jnp
import numpy as np


def interp_columns(x, xq, *ys, left=None, right=None):
    """np.interp along the last axis, for every column at once.

    Each column (index over the leading axes) has its own ascending nodes
    x[..., :]; the queries xq are shared by all columns ((nq,)) or given per
    column ((..., nq)). The formula is np.interp's; results agree with it to
    rounding (np.interp may fuse the multiply-add, a 1-ulp difference).

    With any JAX array among the arguments the same formula runs in jax.numpy
    and returns JAX arrays, so it can be traced (jit, vmap, grad). The
    ascending check is then skipped for tracers, whose values are not known.

    Args:
        x: (..., n) nodes, ascending along the last axis (n >= 2).
        xq: (nq,) or (..., nq) query points (the leading axes broadcast
            to x's).
        *ys: Values on the nodes, each (..., n).
        left: Value below each column's first node (default: its first y).
        right: Value above each column's last node (default: its last y).

    Returns:
        A tuple with one (..., nq) array per y.

    Raises:
        ValueError: If x has fewer than 2 nodes or is not ascending
            (non-decreasing) along its last axis, or xq is a scalar or its
            leading axes do not broadcast to x's.
    """
    use_jax = any(isinstance(a, jax.Array) for a in (x, xq) + ys)
    xp = jnp if use_jax else np
    x = xp.asarray(x, float)
    n = x.shape[-1]
    if n < 2:
        raise ValueError(f'interp_columns needs >= 2 nodes, got {n}')
    if not isinstance(x, jax.core.Tracer) and np.any(
            np.diff(np.asarray(x), axis=-1) < 0):
        raise ValueError('interp_columns: the nodes x must be ascending '
                         'along the last axis (reverse descending columns)')
    xq = xp.asarray(xq, float)
    if xq.ndim == 0:
        raise ValueError('interp_columns: xq must be at least 1-D, got a '
                         'scalar; pass [xq]')
    # (nq,) is shared by every column; (..., nq) must broadcast to them.
    xq = xp.broadcast_to(xq, x.shape[:-1] + xq.shape[-1:])
    # Node j with x[j] <= xq < x[j + 1], as np.interp's binary search.
    if use_jax:
        j = jax.vmap(lambda xc, qc: jnp.searchsorted(xc, qc, side='right'))(
            x.reshape(-1, n), xq.reshape(-1, xq.shape[-1])).reshape(
                xq.shape) - 1
    else:
        # One leading index (e.g. latitude row) at a time keeps the
        # (nq x n) comparison small.
        j = np.empty(xq.shape, int)
        for row in (np.ndindex(x.shape[:1]) if x.ndim > 1 else [Ellipsis]):
            j[row] = (x[row][..., None, :] <= xq[row][..., :, None]).sum(-1) - 1
    j = xp.clip(j, 0, n - 2)
    x0 = xp.take_along_axis(x, j, -1)
    x1 = xp.take_along_axis(x, j + 1, -1)
    below = xq < x[..., :1]
    above = xq > x[..., -1:]
    at_end = xq == x[..., -1:]
    out = []
    for y in ys:
        y = xp.broadcast_to(xp.asarray(y, float), x.shape)
        y0 = xp.take_along_axis(y, j, -1)
        y1 = xp.take_along_axis(y, j + 1, -1)
        # Repeated end nodes give dx = 0 where the result is replaced below;
        # a masked 0 / 0 would still turn a gradient to NaN.
        dx = x1 - x0
        slope = xp.where(dx > 0, (y1 - y0) / xp.where(dx > 0, dx, 1.0), 0.0)
        v = slope * (xq - x0) + y0
        v = xp.where(at_end, y[..., -1:], v)
        v = xp.where(below, y[..., :1] if left is None else left, v)
        v = xp.where(above, y[..., -1:] if right is None else right, v)
        out.append(v)
    return tuple(out)


def bracket_clamped(grid, values):
    """Returns linear-interpolation brackets, held at the grid's edges.

    Args:
        grid: (n,) ascending nodes (n >= 2).
        values: Points to interpolate at.

    Returns:
        (index, weight): value = (1 - weight) f[index] + weight f[index + 1].

    Raises:
        ValueError: If grid has fewer than 2 nodes or is not strictly
            ascending.
    """
    grid = np.asarray(grid, float)
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError('bracket_clamped: the grid must be 1-D, strictly '
                         f'ascending, with >= 2 nodes (got {grid.size})')
    values = np.clip(np.asarray(values, float), grid[0], grid[-1])
    index = np.clip(
        np.searchsorted(grid, values, 'right') - 1, 0, grid.size - 2)
    weight = (values - grid[index]) / (grid[index + 1] - grid[index])
    return index, weight


def bilinear(table, i, wi, j, wj):
    """Interpolates a 2-D table between two bracket_clamped brackets.

    Args:
        table: (ni, nj) values on the nodes.
        i: Index along the first axis (bracket_clamped's), any shape.
        wi: Its weight, broadcastable with i.
        j: Index along the second axis, broadcastable with i.
        wj: Its weight, broadcastable with j.

    Returns:
        The interpolated values, shaped as i, j broadcast.
    """
    return ((1 - wi) * (1 - wj) * table[i, j] + wi *
            (1 - wj) * table[i + 1, j] + (1 - wi) * wj * table[i, j + 1] +
            wi * wj * table[i + 1, j + 1])
