GCM grids, clouds and opacity tables
====================================

The inputs the spectra are computed from: GCM grids, clouds and opacity
tables.

Atmospheres
-----------

``striker.atmosphere.gcm`` builds an ``Atmosphere``:

``read_rm(run_dir)``
   An RM GCM run (fort.7 / fort.26 / fort.50, or fort.2600 / fort.5000). With
   ``clouds=True`` or ``'auto'`` it also builds the run's Roman & Rauscher
   condensate clouds (``rm_clouds.py``).
``read_tp_table(source, r_planet, ...)``
   A plain lat / lon / P / T [/ u / v] table, in hydrostatic balance.
``atm.with_temperature(T)``
   An atmosphere with temperature T, re-balanced hydrostatically.

``read_rm`` follows the GCM post-processing: sigma levels, the GCM's own
hydrostatics from the surface, and a uniform altitude grid. The gravity is
constant by default (``vary_gravity=True`` uses g = GM / r^2). The grid's
bottom (z = 0) is the lowest altitude where any column reaches
``p_bottom_bar`` (10 bar by default). Levels below it are not in the grid.
There are two differences from the post-processing. The whole planet is kept
(no hemisphere mirroring). Above a column's own top, T is held at its top
value and P continues isothermally, so spectra are smooth functions of the GCM
fields.

Conventions:

- latitude and longitude in degrees; longitude 0 is the substellar point; the
  east limb is at 90 deg at phase 0;
- altitude in m, descending: index 0 is the top, and the last is 0 at the
  bottom level;
- pressure in Pa;
- winds in m/s: ``vel_ew`` eastward, ``vel_ns`` northward.

The data root of the Mie tables is on :doc:`settings` (``STRIKER_CLOUD_DATA``).

Clouds
------

``striker.atmosphere.clouds`` holds what the spectra functions take as their
``clouds=`` argument:

``Cloud(field, spectrum, name, albedo, asymmetry, albedo_field, asymmetry_field)``
   The extinction field(cell) [1/m] times spectrum(lambda). The
   single-scattering albedo and asymmetry (used in emission) are numbers or
   functions of wavelength. Each can be multiplied by a spatial factor
   (``albedo_field``, ``asymmetry_field``). ``gray_deck(p_top_bar, ...)`` and
   ``power_law_haze(cross_section, gamma, ...)`` build common ones.
``BinnedCloud(field, bin, ext, albedo, asymmetry, table_wavelength_um, name, column_tau_native)``
   Optical properties that vary with position: each cell picks a row of
   per-wavelength tables. ``gcm.read_rm`` with ``clouds=True`` or ``'auto'``
   returns one per Roman & Rauscher condensate species, with one table row per
   pressure of the Mie tables.

Example::

    from striker import clouds, spectra
    spec = spectra.transmission(atm, opac, R_STAR,
                                clouds=clouds.gray_deck(p_top_bar=1e-2))
    spec = spectra.emission(
        atm, opac, R_STAR, T_STAR, orbital_distance=a,
        clouds=atm.clouds + [clouds.power_law_haze(1e-30, gamma=-4,
                                                   albedo=1.0)])

``field`` is an (nlat, nlon, ntau) array on the atmosphere's cells [1/m], or a
function (T [K], P [Pa]) that returns that array. ``spectrum`` is None (gray),
or a function of ``wavelength_um`` (nw,) that returns a (nw,) dimensionless
shape.

``prepare(clouds, T, P, wavelength_um)`` turns any list of clouds into
``CloudArrays``, the one form both backends use: each cloud's extinction
field, each cell's table row, and the tables on the wavelength grid. A
``Cloud`` is one row.

In transmission, the cloud extinction adds to the gas's before the ray
integral. In emission it also sets each cell's single-scattering albedo and
asymmetry for the two-stream solve. Clouds are not Doppler-shifted: their
spectra are smooth on the scale of a wind shift. Between levels a cloud is
treated like the gas opacity, with one exception. With ``shell='linear'``, the
fast transmission backend makes an opaque gray deck a hard surface
(``opaque_deck_top_pa``). Interpolating a 0 / opaque extinction would put its
top at the highest neighbouring cell's.

Opacity tables
--------------

``striker.opacity.table`` holds a total-opacity table. There are three
sources and one table type (``OpacityTable``), so any backend can use any
source:

``OpacityTable.from_dat``
   CHIMERA-format ``opac<species>.dat`` cross-section tables, plus a CIA table
   and an equilibrium-chemistry table. The chemistry table is interpolated
   onto the cross-section (T, P) grid if it is on another one. These are the C
   code's inputs, for example the R = 1e6 ``opac*_hires.dat`` set.
``OpacityTable.from_pca``
   cortecs-form PCA-compressed cross sections (``<sp>_vectors.npy``,
   ``<sp>_pca_coeffs.npy``, ``temperatures.txt``, ``pressures.txt`` [bar], and
   the reference wavenumber grid [cm^-1]). It reads a chosen wavelength range
   and sampling, and interpolates the chemistry onto the PCA nodes:
   log10 sigma(T, P, wno) = sum_c vectors[T, c] coeffs[wno, c, P].
   The table sits on the PCA's (T, P) nodes, plus extra low-pressure nodes
   (``extra_low_p_bar``). The lookup is piecewise linear in T and log P
   between nodes.
``OpacityTable.from_prt``
   petitRADTRANS (pRT 3) line-by-line and CIA HDF5 files
   (``striker.opacity.prt``). It reads a wavelength window and stride at a
   time, so memory follows the output, not the files. ``prt_to_file`` writes
   a table bigger than memory straight to disk.

Tables save to HDF5 (.h5, chunked along wavelength: ``OpacityTable.load`` can
read just a window) or .npz.

Units: T [K], P [Pa] (as the GCM readers), and wavelength [m], ascending. A
table also has the attribute names ``raystrike.py`` expects of its
``grid_ref`` (``temperatures``, ``pressures_log10``, ``lambdas``), so it can be
passed there.

The lookup
----------

``striker.opacity.lookup`` interpolates a table. Tables are stored as
log10(kappa), as ``opacity.OpacityTable``'s ``log10_kappa`` (and
``totalopac_log10.c``) store them. ``lookup_kappa`` interpolates in log10 space
and returns the result in linear space, as the C code's ``lint3D(...)``
followed by ``pow(10.0, ...)`` does.

The lookup is one vectorized JAX function (``searchsorted``, gather and a
weighted sum), so it works under ``jit`` and ``vmap``. It is differentiable
with respect to temperature, pressure and wavelength. The bucket choice is a
discrete step, but the returned kappa is a smooth (linear-in-log) function of
the query within its bucket. The gradient has a real kink at the grid nodes,
as for any piecewise-linear table. So a finite-difference check that straddles
a node, or uses a step larger than the query's distance from one, disagrees
with the analytic gradient. Away from nodes both agree to ~1e-9 relative.

Precision
^^^^^^^^^

Importing striker turns on float64 (``jax_enable_x64``). That must happen
before any JAX arrays are created in the process. The queries follow the
configured precision. Interpolating log10 kappa in float32 is accurate to
~1e-6 relative (measured). It is striker's default for the lookups. Only the
pressures need care: their log is taken in the query dtype, so pass P that
float32 can represent, or float64. Wavelengths in metres need float64 at high
resolution: float32's 6e-8 relative spacing is 0.06 pixel at R = 1e6 (up to
~0.15 dex in a line wing). The fast transmission backend reads the table by
wavelength index. The raystrike backend passes float64 wavelengths. Forward
emission's point kernel (clouds, Doppler, ``full_solve``, contributions)
passes them in its dtype, float32 by default. That is 6e-4 pixel at R = 1e4,
but 0.06 pixel at R = 1e6.

JAX's Metal backend on Apple silicon has no float64: any float64 operation
fails there. Run with ``JAX_PLATFORMS=cpu``.

Outside the table
^^^^^^^^^^^^^^^^^

The lookup is clamped in temperature, in wavelength, and above the highest
pressure. Every interpolation weight is clipped to [0, 1], so a query beyond
those edges takes the edge value. The C code's linear extrapolation in T
(``Locate`` / ``lint3D``) reaches +40 dex at 10000 K on the tutorial tables.

Below the table's lowest pressure the lookup extrapolates. kappa is per
volume, so it falls with the number density. log10 kappa continues with slope
``LOW_PRESSURE_SLOPE = 1`` in log10 P from its value at P_min:
kappa(P) = kappa(P_min) * P / P_min (``low_pressure_log10_shift``). Slope 1
holds for Rayleigh scattering, and for line cores: they are Doppler-broadened
at those pressures, so the cross section per molecule no longer depends on P.

Collision-induced absorption scales as P^2, so the tables' totals (lines and
CIA, which cannot be separated) fall at least that fast. At the tables' P_min
(1e-4 Pa for the R1000 tutorial table, 1e-6 Pa for the R1e6 set), CIA is
negligible next to the lines. H2-H2 CIA at its ~2.4 um peak (~1e-45 cm^5,
i.e. ~1e-6 cm^-1 amagat^-2) gives ~4e-24 1/m at 1e-4 Pa and 1000 K. That is
below ~1e-3 of the tutorial table's weakest kappa there (3e-21 1/m; median
2e-15). So slope 1 is the total's slope to ~0.1%.

The one slope applies to the whole table. A table that stops at a high
pressure, where CIA dominates, falls off faster than this extrapolation
assumes. The error stays small: a pure kappa ~ P^2 table gives +0.004 ppm
with P_min = 1e3 Pa, and +0.28 ppm with 1e4 Pa. ``OpacityTable.from_prt`` and
``from_pca`` add pressure nodes above their tables' top (``extra_low_p_bar``,
by default down to 1e-4 Pa). The cross sections are held at the top values,
and the number density follows P. ``from_prt`` computes CIA as alpha n_1 n_2,
so it scales as n^2 there. Clamping at P_min instead would make extended
atmospheres too opaque: up to ~7 ppm at line cores on the tutorial's
``extend_top(5)``.

petitRADTRANS files
-------------------

``striker.opacity.prt`` reads petitRADTRANS (pRT 3) opacity files, a window at
a time. pRT 3 keeps its opacities in HDF5 files under its input-data folder:

- line-by-line cross sections, ``*.xsec.petitRADTRANS.h5``: ``'xsecarr'``
  with axes (pressure, temperature, wavenumber) [cm^2 / molecule], the
  wavenumbers ``'bin_edges'`` [cm^-1, ascending], ``'p'`` [bar], ``'t'`` [K],
  ``'mol_mass'`` [amu] and ``'mol_name'``;
- collision-induced absorption, ``*.ciatable.petitRADTRANS.h5``: ``'alpha'``
  with axes (temperature, wavenumber) [cm^-1 amagat^-2], ``'wavenumbers'``
  [cm^-1], ``'t'`` [K] and the two partners in ``'mol_name'``.

A line-by-line file covers 0.3-28 um at R = 1e6: several GB per species.
Nothing here reads a whole line-by-line file. ``LineFile.window`` turns a
wavelength window into an index range. ``LineFile.read`` takes that range and
a stride, and HDF5 reads only those points from disk. pRT's grids are uniform
in ln wavelength, so a stride is a constant resolution. Memory scales with
what is kept, not with the file. A CIA file is small, and ``CIAFile`` reads it
whole.

``OpacityTable.from_prt`` (in ``striker.opacity``) builds a total-opacity
table from these readers; this module only reads.

Units: the readers return pRT's own units (above), and ``OpacityTable.from_prt``
converts them to SI. CIA's alpha is the absorption coefficient at a density
of 1 amagat of each partner. So kappa = alpha (n_1 / L0) (n_2 / L0), with L0
the Loschmidt number (as pRT's own ``Radtrans._interpolate_cia``).
