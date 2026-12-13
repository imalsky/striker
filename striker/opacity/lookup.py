"""Vectorized trilinear lookup of an opacity table.

Maps (temperature, pressure, wavelength) -> kappa [1/m for an OpacityTable,
or whatever units the table is in], replacing the scalar Locate() + lint3D()
interpolation in the C reference's interpol.c / utils.c, used by
rt_transmission_doppler.c and rt_emission_2stream_multiphase.c.

Convention: tables are stored as log10(kappa), as opacity.OpacityTable's
log10_kappa (and totalopac_log10.c) store them. lookup_kappa interpolates in
log10 space and returns the result in linear space, the same as the C code's
lint3D(...) followed by pow(10.0, ...).

The lookup is a single vectorized JAX function (searchsorted + gather +
weighted sum) rather than a per-point scalar loop, with no Python-level
branching on array values, so it is jit/vmap-able as-is. It is
differentiable with respect to temperature, pressure and wavelength:
searchsorted's bucket choice is a discrete, non-differentiable step, but the
returned kappa is a smooth (linear-in-log-space) function of the query
*within* whatever bucket autodiff evaluates it in, which is the standard,
correct behavior for this kind of table lookup. One caveat inherent to any
piecewise-linear table, not specific to this implementation: the gradient
has a real kink exactly at grid nodes (different slope on each side), so a
finite-difference check straddling a node -- or using a step size larger
than the query's distance from one -- will disagree with the analytic
gradient. Away from nodes both agree to ~1e-9 relative.

Precision (float32 vs float64) is a process-global JAX setting, not
something this module decides: importing striker enables float64
(jax_enable_x64), which must happen before any JAX arrays are created in the
process. This module just uses jnp.asarray without an explicit dtype, so
queries follow the configured precision. Interpolating log10 kappa in
float32 is fine (measured: ~1e-6 relative; striker's default for the
lookups); only the pressures need care (their log is taken in the query
dtype, so pass P that float32 can represent, or float64). Wavelengths in
metres need float64 at high resolution: float32's 6e-8 relative spacing is
0.06 pixel at R = 1e6 (up to ~0.15 dex in a line wing). The transmission
backends pass float64 wavelengths; forward emission's point kernel (clouds,
Doppler, contributions) passes them in its dtype, float32 by default, which
is 6e-4 pixel at R = 1e4 but 0.06 pixel at R = 1e6.

Outside the table the lookup is CLAMPED in temperature, wavelength and
above the highest pressure: every interpolation weight is clipped to [0, 1],
so a query beyond those edges takes the edge value. Linear extrapolation in
T (the C code's Locate / lint3D behaviour) reached +40 dex at 10000 K on the
tutorial tables.

Below the table's LOWEST pressure the lookup EXTRAPOLATES: kappa is per
volume, so it falls with the number density, and log10 kappa continues with
slope LOW_PRESSURE_SLOPE = 1 in log10 P from its value at P_min:
kappa(P) = kappa(P_min) * P / P_min (low_pressure_log10_shift). Slope 1 holds
for Rayleigh scattering and for line cores (Doppler-broadened at those
pressures, so the cross-section per molecule no longer depends on P).
Collision-induced absorption scales as P^2, so the tables' totals (lines +
CIA, not separable) fall at least that fast; at the tables' P_min
(1e-4 Pa for the R1000 tutorial table, 1e-6 Pa for the R1e6 set) CIA is
negligible next to the lines: H2-H2 CIA at its ~2.4 um peak (~1e-45 cm^5,
i.e. ~1e-6 cm^-1 amagat^-2) gives ~4e-24 1/m at 1e-4 Pa and 1000 K, below
~1e-3 of the tutorial table's weakest kappa there (3e-21 1/m; median 2e-15),
so slope 1 is the total's slope to ~0.1%. The one slope applies to the
whole table: a table that stops at a high pressure where CIA dominates
falls off faster than this extrapolation assumes, but the error stays small
(a pure kappa ~ P^2 table gives +0.004 ppm with P_min = 1e3 Pa and +0.28 ppm
with 1e4 Pa), and OpacityTable.from_prt / from_pca already extend their
tables down to 1e-4 Pa with CIA scaled as n^2. Clamping instead (round 6) made
extended atmospheres too opaque: up to ~7 ppm at line cores on the
tutorial's extend_top(5).

Note: Apple's Metal/MPS JAX backend does not support float64 at all -- any
x64 op on it fails outright; it is not a silent precision downgrade. Run with
`JAX_PLATFORMS=cpu` (environment variable) if you hit it.
"""
import jax.numpy as jnp
import numpy as np

from striker.utils import constants

# Slope of log10 kappa in log10 P below the table's lowest pressure (kappa
# per volume proportional to the number density; see the module docstring).
LOW_PRESSURE_SLOPE = 1.0
# Rounding slack [dex] at the lowest pressure node (float32 log10 P).
_LOW_P_TOLERANCE_DEX = 1e-6


def low_pressure_log10_shift(pressures_log10, log_pressure):
    """Returns the log10 kappa correction below a table's lowest pressure.

    Zero at and above the lowest pressure node; below it,
    LOW_PRESSURE_SLOPE * (log10 P - log10 P_min), so that kappa(P) =
    kappa(P_min) * (P / P_min). Every lookup (this module's, emission's,
    raystrike's and the fast backend's) adds it to the clamped log10 kappa.
    Its gradient is finite everywhere. (It starts _LOW_P_TOLERANCE_DEX below
    the node, so a query at the node itself, whose log10 can differ from the
    grid's by an ulp, still returns the node's value exactly; continuous.)

    Args:
        pressures_log10: Ascending log10 pressure grid of the table.
        log_pressure: log10 of the query pressures, in the grid's units.

    Returns:
        The shift, the shape of log_pressure (<= 0).
    """
    return LOW_PRESSURE_SLOPE * jnp.minimum(
        log_pressure - jnp.asarray(pressures_log10)[0] + _LOW_P_TOLERANCE_DEX,
        0.0)


def check_real_dtype(name, values):
    """Raises ValueError unless values holds real numbers (not bool, complex,
    string or object).

    float() would turn True into 1.0 and drop a complex part, so a grid or a
    table of them would pass as a different one.

    Args:
        name: What the values are, for the message.
        values: Array or sequence.

    Raises:
        ValueError: If the dtype is not integer or floating.
    """
    kind = np.asarray(values).dtype.kind
    if kind not in 'iuf':
        raise ValueError(f'{name} must be real numbers, not dtype '
                         f'{np.asarray(values).dtype} (bool and complex '
                         'values would be changed silently)')


def check_ascending(name, values, size=None):
    """Raises ValueError unless values is a finite, strictly ascending 1-D axis
    of at least 2 values.

    The lookups bracket a query by binary search, so an axis that is not
    ascending gives wrong values, not an error. They need a pair of nodes to
    interpolate between, so a 1-value axis is refused too.

    Args:
        name: The axis's name, for the message.
        values: The axis values (host array or sequence).
        size: Required length, or None for any.

    Raises:
        ValueError: If the axis is not real numbers, not 1-D, has another
            length than size or fewer than 2 values, has a non-finite value,
            or does not strictly ascend.
    """
    check_real_dtype(name, values)
    x = np.asarray(values, float)
    if x.ndim != 1 or (size is not None and x.size != size):
        want = '' if size is None else f' with {size} values'
        raise ValueError(f'{name} must be 1-D{want}, not shape {x.shape}')
    if x.size < 2:
        raise ValueError(f'{name} must have at least 2 values to interpolate '
                         f'between, not {x.size}')
    bad = np.flatnonzero(~np.isfinite(x))
    if bad.size:
        raise ValueError(f'{name} must be finite: value {bad[0]} is '
                         f'{x[bad[0]]}')
    down = np.flatnonzero(np.diff(x) <= 0.0)
    if down.size:
        k = down[0] + 1
        raise ValueError(
            f'{name} must be strictly ascending: value {k} ({x[k]:.6g}) is '
            f'not above value {k - 1} ({x[k - 1]:.6g}); sort it, and reorder '
            'the table along that axis')


def floor_log10_kappa(log10_kappa):
    """Refuses a log10 kappa table holding NaN, +inf or a value above
    constants.LOG10_KAPPA_MAX, and floors -inf.

    -inf (kappa = 0, e.g. np.log10 of a table with zeros) becomes
    constants.LOG10_TINY: the lookups weight neighbouring nodes by 0, and
    0 x -inf would give NaN. Checked one row of the first axis at a time, so
    a GB-scale table (or an h5py dataset) needs no full-size temporary.

    Args:
        log10_kappa: (nT, nP, nw) log10 kappa [1/m] table.

    Returns:
        log10_kappa itself if it holds no -inf, else a floored copy.

    Raises:
        ValueError: If the table is not real numbers, or holds NaN, +inf or a
            value above constants.LOG10_KAPPA_MAX.
    """
    neg_inf = False
    for row in log10_kappa:
        row = np.asarray(row)
        check_real_dtype('log10_kappa', row)
        if np.isnan(row).any() or np.isposinf(row).any():
            raise ValueError(
                'log10_kappa holds NaN or +inf: an opacity must be finite '
                '(kappa = 0 is fine; it is floored at '
                f'{constants.LOG10_TINY:g})')
        if row.size and row.max() > constants.LOG10_KAPPA_MAX:
            raise ValueError(
                f'log10_kappa reaches {row.max():g}, above '
                f'{constants.LOG10_KAPPA_MAX:g} (kappa = '
                f'1e{constants.LOG10_KAPPA_MAX:g} 1/m): is it kappa itself, '
                'or in other units, rather than log10 kappa [1/m]?')
        neg_inf = neg_inf or bool(np.isneginf(row).any())
    if neg_inf:
        return np.maximum(np.asarray(log10_kappa), constants.LOG10_TINY)
    return log10_kappa


def bracket(grid, query):
    """Finds the lower bracketing index of each query point in a grid.

    The index is clipped so that [index, index + 1] is always a valid pair:
    out-of-range queries get the end bracket, as Locate() in utils.c does.
    interp_weight then clamps the weight, so the lookup takes the edge value
    there (the C code extrapolated linearly).

    Args:
        grid: Ascending 1-D array.
        query: Array of query values.

    Returns:
        Integer array of lower-bracket indices, the shape of query.
    """
    idx = jnp.searchsorted(grid, query, side='right') - 1
    return jnp.clip(idx, 0, len(grid) - 2)


def bracket_weight(grid, query):
    """Finds the lower bracketing node of each query and its linear weight.

    The index is bracket()'s and the weight interp_weight()'s, clipped to
    [0, 1]: a query beyond the grid takes the edge value (clamped, not
    extrapolated).

    Args:
        grid: Ascending 1-D array.
        query: Array of query values.

    Returns:
        (index, weight), each the shape of query: the lower node and the
        weight of the node above it.
    """
    index = bracket(grid, query)
    return index, interp_weight(grid[index], grid[index + 1], query)


def blend_bilinear(table, i, wi, j, wj):
    """Blends the four table values around each query point.

    Args:
        table: (ni, nj, ...) values on a grid.
        i: Lower node on the first axis, from bracket_weight.
        wi: Weight of the node above i, the shape of i.
        j: Lower node on the second axis.
        wj: Weight of the node above j, the shape of j.

    Returns:
        (i.shape + trailing axes of table): the bilinear blend.
    """
    trailing = (None,) * (table.ndim - 2)
    wi, wj = wi[(...,) + trailing], wj[(...,) + trailing]
    lower = table[i, j] * (1 - wj) + table[i, j + 1] * wj
    upper = table[i + 1, j] * (1 - wj) + table[i + 1, j + 1] * wj
    return lower * (1 - wi) + upper * wi


def _bracket_ln_uniform(grid, query):
    """bracket() for a grid uniform in ln(grid), without a binary search.

    The grid must be uniform in ln(grid) to well under half a step. The index
    is computed arithmetically from the mean ln spacing, then corrected by up
    to two steps each way against the grid itself, so it is exactly
    bracket()'s answer -- without the binary search, which costs ~log2(n)
    gathers per query point. The caller must check the grid's uniformity.
    """
    n = grid.shape[0]
    lg0 = jnp.log(grid[0])
    step = (jnp.log(grid[-1]) - lg0) / (n - 1)
    idx = jnp.clip(jnp.floor((jnp.log(query) - lg0) / step), 0,
                   n - 2).astype(jnp.int32)
    for _ in range(2):
        idx = jnp.where(
            (idx < n - 2) & (grid[jnp.minimum(idx + 1, n - 1)] <= query),
            idx + 1, idx)
        idx = jnp.where((idx > 0) & (grid[idx] > query), idx - 1, idx)
    return idx


def interp_weight(lo, hi, query):
    """Computes the linear-interpolation weight of query between lo and hi.

    Degenerate brackets (lo == hi) contribute nothing, since the two corners
    are identical anyway. The weight is clipped to [0, 1]: a query outside
    its bracket (beyond the grid's ends) takes the edge value, never an
    extrapolation.

    Args:
        lo: Lower bracket values.
        hi: Upper bracket values.
        query: Query values.

    Returns:
        The weight: 0 at the low bracket, 1 at the high one (0 where
        lo == hi).
    """
    span = hi - lo
    w = jnp.where(span != 0, (query - lo) / jnp.where(span != 0, span, 1.0),
                  0.0)
    return jnp.clip(w, 0.0, 1.0)


def query_indices_weights(temperatures,
                          pressures_log10,
                          lambdas,
                          temperature,
                          pressure,
                          wavelength,
                          ln_uniform=False):
    """Computes the grid indices and weights of a trilinear lookup.

    This is the "where in the grid am I" half of lookup_kappa, factored out
    so it can be computed once and reused across several tables that share
    the same (temperatures, pressures_log10, lambdas) grid. Redoing it per
    table wastes the bracket search and weight computation, though not the
    gather-and-blend in apply_lookup, which genuinely differs per table.

    Args:
        temperatures: (ntemp,) ascending temperature grid.
        pressures_log10: (npressure,) ascending log10(pressure) grid.
        lambdas: (nlambda,) ascending wavelength grid.
        temperature: Query temperatures.
        pressure: Query pressures, linear (log10'd internally).
        wavelength: Query wavelengths.
        ln_uniform: If True, lambdas is uniform in ln(lambda) and the
            wavelength bracket is found arithmetically (_bracket_ln_uniform)
            instead of by binary search.

    Returns:
        (m, n, i, wt, wp, wl): the lower-bracket indices and weights in
        temperature, pressure and wavelength. Pass these to
        apply_lookup(log10_kappa_table, m, n, i, wt, wp, wl) for each table.
    """
    # The grids may be NumPy (e.g. an OpacityTable's): as jnp arrays they
    # can be indexed by traced indices under jit / vmap.
    temperatures = jnp.asarray(temperatures)
    pressures_log10 = jnp.asarray(pressures_log10)
    lambdas = jnp.asarray(lambdas)
    temperature = jnp.asarray(temperature)
    pressure = jnp.asarray(pressure)
    wavelength = jnp.asarray(wavelength)
    log_pressure = jnp.log10(pressure)

    m = bracket(temperatures, temperature)
    n = bracket(pressures_log10, log_pressure)
    i = _bracket_ln_uniform(lambdas, wavelength) if ln_uniform else bracket(
        lambdas, wavelength)

    wt = interp_weight(temperatures[m], temperatures[m + 1], temperature)
    wp = interp_weight(pressures_log10[n], pressures_log10[n + 1], log_pressure)
    wl = interp_weight(lambdas[i], lambdas[i + 1], wavelength)

    return m, n, i, wt, wp, wl


def apply_lookup(log10_kappa_table, m, n, i, wt, wp, wl):
    """Gathers the 8 corners of each query's cell and blends them.

    This is the second half of lookup_kappa, given indices and weights from
    query_indices_weights (possibly shared across several tables, if they are
    on the same grid).

    Args:
        log10_kappa_table: (ntemp, npressure, nlambda) table, log10 space;
            a jnp array under jit (a NumPy table can't be indexed by traced
            indices; lookup_kappa converts it).
        m: Temperature lower-bracket indices.
        n: Pressure lower-bracket indices.
        i: Wavelength lower-bracket indices.
        wt: Temperature weights.
        wp: Pressure weights.
        wl: Wavelength weights.

    Returns:
        The interpolated kappa in linear space (10**...), clamped at every
        table edge: lookup_kappa also applies low_pressure_log10_shift, which
        callers of this function must add themselves.
    """
    c000 = log10_kappa_table[m, n, i]
    c001 = log10_kappa_table[m, n, i + 1]
    c010 = log10_kappa_table[m, n + 1, i]
    c011 = log10_kappa_table[m, n + 1, i + 1]
    c100 = log10_kappa_table[m + 1, n, i]
    c101 = log10_kappa_table[m + 1, n, i + 1]
    c110 = log10_kappa_table[m + 1, n + 1, i]
    c111 = log10_kappa_table[m + 1, n + 1, i + 1]

    c00 = c000 * (1 - wl) + c001 * wl
    c01 = c010 * (1 - wl) + c011 * wl
    c10 = c100 * (1 - wl) + c101 * wl
    c11 = c110 * (1 - wl) + c111 * wl

    c0 = c00 * (1 - wp) + c01 * wp
    c1 = c10 * (1 - wp) + c11 * wp

    log_kappa = c0 * (1 - wt) + c1 * wt

    return 10.0**log_kappa


def lookup_kappa(temperatures,
                 pressures_log10,
                 lambdas,
                 log10_kappa_table,
                 temperature,
                 pressure,
                 wavelength,
                 ln_uniform=False):
    """Trilinearly interpolates a log10 opacity table at query points.

    For repeated lookups against several tables sharing the same grid, call
    query_indices_weights once and apply_lookup per table instead; that
    avoids redoing the bracket search and weight computation for every
    table.

    Args:
        temperatures: (ntemp,) ascending temperature grid.
        pressures_log10: (npressure,) ascending log10(pressure) grid,
            matching opac.Plog10 in the C code.
        lambdas: (nlambda,) ascending wavelength grid.
        log10_kappa_table: (ntemp, npressure, nlambda) table in log10 space.
        temperature: Broadcastable query temperatures.
        pressure: Broadcastable query pressures. These are linear (log10'd
            internally), matching how rt_transmission_doppler.c passes
            already-log10'd pressures into Locate/lint3D but linear
            pressures everywhere else.
        wavelength: Broadcastable query wavelengths.
        ln_uniform: If True, lambdas is uniform in ln(lambda) (see
            query_indices_weights).

    Returns:
        The interpolated kappa, in linear space: clamped outside the table
        in T, wavelength and above its highest pressure, and falling as P
        below its lowest one (low_pressure_log10_shift).
    """
    m, n, i, wt, wp, wl = query_indices_weights(temperatures, pressures_log10,
                                                lambdas, temperature, pressure,
                                                wavelength, ln_uniform)
    kappa = apply_lookup(jnp.asarray(log10_kappa_table), m, n, i, wt, wp, wl)
    shift = low_pressure_log10_shift(pressures_log10,
                                     jnp.log10(jnp.asarray(pressure)))
    return kappa * 10.0**shift
