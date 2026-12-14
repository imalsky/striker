GCM grids, clouds and opacity tables
====================================

The inputs the spectra are computed from: GCM grids, clouds and opacity tables.

``striker.atmosphere.gcm``
--------------------------

read_rm(run_dir)
    An RM GCM run (fort.7 / fort.26 / fort.50, or fort.2600 / fort.5000),
    with its Roman & Rauscher condensate clouds if it has them
    (rm_clouds.py).
read_tp_table(table, ...)
    A plain lat / lon / P / T [/ u / v] table, in hydrostatic balance.
atm.with_temperature(T)
    A new temperature field, re-balanced hydrostatically.

read_rm follows the GCM post-processing (sigma levels, the GCM's own
constant-gravity hydrostatics from the surface, a uniform altitude grid,
everything below the lowest p_bottom_bar altitude dropped: 10 bar by
default), except that the whole planet is kept (no hemisphere mirroring), and
above a column's own top T is held at its top value and P continues
isothermally, so spectra are smooth functions of the GCM fields.

Conventions: latitude / longitude in degrees, longitude 0 = substellar point,
east limb at 90 deg at phase 0; altitude in m, descending (index 0 = top,
last = 0 at the bottom level); pressure in Pa; winds in m/s (vel_ew eastward,
vel_ns northward).

``striker.atmosphere.clouds``
-----------------------------

Cloud(field, spectrum, albedo, asymmetry, albedo_field, asymmetry_field)
    Extinction field(cell) [1/m] times spectrum(lambda). The single-scattering
    albedo and asymmetry (used in emission) are numbers or functions of
    wavelength, optionally multiplied by a spatial factor (albedo_field,
    asymmetry_field). gray_deck(p_top_bar, ...) and
    power_law_haze(cross_section, gamma, ...) build common ones.
BinnedCloud(field, bin, ext, albedo, asymmetry, table_wavelength_um)
    Optical properties that vary with position: each cell picks a row of
    per-wavelength tables. gcm.read_rm returns one per Roman & Rauscher
    condensate species, with one table row per pressure of the Mie tables.

Example::

    from striker import clouds, spectra
    spec = spectra.transmission(atm, opac, R_STAR,
                                clouds=clouds.gray_deck(p_top_bar=1e-2))
    spec = spectra.emission(
        atm, opac, R_STAR, T_STAR, orbital_distance=a,
        clouds=atm.clouds + [clouds.power_law_haze(1e-30, gamma=-4,
                                                   albedo=1.0)])

field: an (nlat, nlon, ntau) array on the atmosphere's cells [1/m], or a
function (T [K], P [Pa]) -> that array.
spectrum: None (gray) or a function wavelength_um (nw,) -> (nw,)
dimensionless shape.

prepare(clouds, T, P, wavelength_um) turns any list of them into CloudArrays,
the one form both backends use: each cloud's extinction field, each cell's
table row, and the tables on the wavelength grid (a Cloud is one row). In
transmission the cloud extinction adds to the gas's before the ray integral;
in emission it also sets each cell's single-scattering albedo and asymmetry
for the two-stream solve. Clouds are not Doppler-shifted (their spectra are
smooth on the scale of a wind shift). Between levels a cloud is treated like
the gas opacity, except that the fast transmission backend makes an opaque
gray deck a hard surface (opaque_deck_top_pa): interpolating a 0 / opaque
extinction would put its top at the highest neighbouring cell's.

``striker.opacity.table``
-------------------------

There are three sources and one table type (OpacityTable), so any backend
can use any source:

OpacityTable.from_dat
    CHIMERA-format opac<species>.dat cross-section tables, plus a CIA table
    and a chemistry table on the same (T, P) grid (the C code's inputs; e.g.
    the R = 1e6 opac*_hires.dat set).
OpacityTable.from_pca
    cortecs-form PCA-compressed cross sections (<sp>_vectors.npy,
    <sp>_pca_coeffs.npy, temperatures.txt, pressures.txt [bar], and the
    reference wavenumber grid [cm^-1]), on a chosen wavelength range and
    sampling, with the chemistry interpolated onto the PCA nodes:
    log10 sigma(T, P, wno) = sum_c vectors[T, c] coeffs[wno, c, P]
    (piecewise linear in T and log P between nodes).
OpacityTable.from_prt
    petitRADTRANS (pRT 3) line-by-line and CIA HDF5 files (striker.opacity.prt),
    read a wavelength window and stride at a time, so memory follows the
    output, not the files; prt_to_file writes a table bigger than memory
    straight to disk.

Tables save to HDF5 (.h5, chunked along wavelength: OpacityTable.load can
read just a window) or .npz.

Units: T [K], P [Pa] (as the GCM readers), wavelength [m] ascending. A table
also has the attribute names raystrike.py expects of its `grid_ref`
(temperatures, pressures_log10, lambdas), so it can be passed there.

``striker.opacity.lookup``
--------------------------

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

``striker.opacity.prt``
-----------------------

- line-by-line cross sections, ``*.xsec.petitRADTRANS.h5``: 'xsecarr' with axes
  (pressure, temperature, wavenumber) [cm^2 / molecule], the wavenumbers
  'bin_edges' [cm^-1, ascending], 'p' [bar], 't' [K], 'mol_mass' [amu] and
  'mol_name';
- collision-induced absorption, ``*.ciatable.petitRADTRANS.h5``: 'alpha' with
  axes (temperature, wavenumber) [cm^-1 amagat^-2], 'wavenumbers' [cm^-1],
  't' [K] and the two partners in 'mol_name'.

A line-by-line file covers 0.3-28 um at R = 1e6: several GB per species.
Nothing here reads a whole file. LineFile.read takes a wavelength window and
a stride (pRT's grids are uniform in ln wavelength, so a stride is a
constant resolution), and HDF5 reads only those points from disk; memory
scales with what is kept, not with the file.

OpacityTable.from_prt (in striker.opacity) builds a total-opacity table
from these readers; this module only reads.

Units: the readers return pRT's own units (above); opacity.py converts to
SI. CIA's alpha is the absorption coefficient at a density of 1 amagat of
each partner, so kappa = alpha (n_1 / L0) (n_2 / L0), with L0 the Loschmidt
number (as pRT's own Radtrans._interpolate_cia).
