"""Roman & Rauscher condensate clouds for the retrieval models.

RMClouds wires the traceable cloud code of striker.atmosphere.rm_clouds
(rm_cloud_tau, remap_species, mie_rows) and striker.atmosphere.clouds
(cell_optics), the same functions gcm.read_rm and the forward spectra use, to
one sample's AtmosphereState: state() puts each species' extinction on the
sample's altitude levels from its native-level temperature, and the instance
is called per wavelength batch like an opacity provider.

Units: SI (K, Pa, m, 1/m); the cloud tables are in wavelength um.
See docs/retrievals.rst.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from striker.atmosphere import clouds as clouds_lib
from striker.atmosphere import rm_clouds
from striker.utils import constants

__all__ = [
    'CloudState', 'RMClouds', 'check_cloud_state', 'check_clouds',
    'gray_deck_kappa'
]

_ASYMMETRY_WEIGHTINGS = ('scattering', 'extinction')
# Opacity of the gray cloud deck in the cells at or below its top [1/m]: tau
# >> 1 on any path.
GRAY_DECK_KAPPA_PER_M = 1.0


def gray_deck_kappa(pressure_pa, cloud_top_pa, dtype):
    """Computes the opacity of a gray cloud deck on the cells.

    The deck is a step on whole cells: every cell at or below its top
    (pressure_pa >= cloud_top_pa) is opaque. Both retrieval models add it to
    the gas opacity. Its gradient with respect to cloud_top_pa is exactly 0
    (a step), so the top cannot be fitted by gradient methods; a smooth deck
    is not implemented.

    Args:
      pressure_pa: Cell pressures [Pa], any shape.
      cloud_top_pa: Cloud-top pressure [Pa].
      dtype: Precision of the result.

    Returns:
      Array of pressure_pa's shape [1/m]: GRAY_DECK_KAPPA_PER_M in the cells
      at or below the top, 0 above; NaN everywhere for a NaN top (a NaN
      compares False, which would silently mean no deck).
    """
    deck = GRAY_DECK_KAPPA_PER_M * (pressure_pa >= cloud_top_pa).astype(dtype)
    return jnp.where(jnp.isnan(cloud_top_pa), jnp.asarray(jnp.nan, dtype),
                     deck)


def check_clouds(clouds, dtype, n_wavelengths):
    """Raises ValueError unless the clouds fit the model they are given to.

    Both models look their clouds up in the opacity provider's precision, so
    the clouds must be built in it: tables of another dtype would run the
    lookup in that one (float64 on a float32 model is slow on GPUs).

    Args:
      clouds: The model's RMClouds, or None.
      dtype: The opacity provider's dtype (the model's precision).
      n_wavelengths: Number of wavelengths of the model.

    Raises:
      ValueError: If the clouds have another number of wavelengths or
        another dtype than the model.
    """
    if clouds is None:
        return
    if clouds.nw != n_wavelengths:
        raise ValueError(f'wavelength_um has {n_wavelengths} values; the '
                         f'clouds have {clouds.nw}: build the RMClouds on '
                         'the same wavelengths')
    if np.dtype(clouds.dtype) != np.dtype(dtype):
        raise ValueError(
            f'the clouds are in {np.dtype(clouds.dtype).name} but the '
            f"opacity provider's dtype is {np.dtype(dtype).name}: build the "
            f'RMClouds with dtype=np.{np.dtype(dtype).name}')


def check_cloud_state(clouds, cloud_state, cloud_arrs, shape):
    """Raises ValueError unless the clouds given to a model call fit it.

    Args:
      clouds: The model's RMClouds, or None if it was built without clouds.
      cloud_state: The call's CloudState, or None.
      cloud_arrs: The call's padded cloud arrays, or None.
      shape: The model's (nlat, nlon, n_levels).

    Raises:
      ValueError: If clouds are given to a model without clouds, are
        missing from a model with clouds, or have the wrong shapes.
    """
    if clouds is None:
        if cloud_state is not None or cloud_arrs is not None:
            raise ValueError('cloud_state and cloud_arrs were given but the '
                             'model was built without clouds: pass clouds= '
                             '(an RMClouds) when building it')
        return
    if cloud_state is None:
        raise ValueError('the model has clouds: pass cloud_state '
                         '(RMClouds.state(...) of this sample)')
    expected = {'extinction': (len(clouds.species),) + tuple(shape),
                'row': tuple(shape)}
    for name, want in expected.items():
        got = jnp.shape(getattr(cloud_state, name))
        if got != want:
            raise ValueError(
                f'cloud_state.{name} has shape {got}; this model needs '
                f'{want} (the species, then (nlat, nlon, n_levels))')


@dataclasses.dataclass(frozen=True, eq=False)
class CloudState:
    """One sample's clouds on its altitude levels.

    A JAX pytree, like AtmosphereState: a batch of samples is a state whose
    fields have a leading sample axis.

    Attributes:
      extinction: (nspecies, nlat, nlon, nlev) extinction at Q_ext = 1 [1/m],
        on the sample's altitude levels (top level first).
      row: (nlat, nlon, nlev) int, each cell's row of the Mie tables.
    """
    extinction: jax.Array
    row: jax.Array


jax.tree_util.register_pytree_node(
    CloudState, lambda s: ((s.extinction, s.row), None),
    lambda _, children: CloudState(*children))


class RMClouds:
    """Condensate clouds that follow each sample's temperature.

    Built once: the species with a nonzero mole fraction, their Mie tables
    on the model's wavelengths, and the native-level constants. Per sample,
    state() gives a CloudState; per wavelength batch, __call__ gives the
    cloud optics of its cells.

    Attributes:
      species: Names of the modelled species (CLOUD_SPECIES order).
      asymmetry_weighting: 'scattering' or 'extinction'.
      dtype: Precision of the tables and the lookup: the model's (the
        provider's), which the model checks.
      arrs: After pad(): dict(ext, albedo, asymmetry), each (nspecies, nrow,
        total).
    """

    def __init__(self,
                 cloud_dir,
                 pressure_native_pa,
                 molef,
                 mtlx,
                 aerosol_layers,
                 met_x_solar,
                 gas_constant,
                 wavelength_um,
                 qext_reference=None,
                 asymmetry_weighting='scattering',
                 dtype=np.float32):
        """Initializes the clouds.

        Args:
          cloud_dir: Directory of the Mie scattering tables.
          pressure_native_pa: (nP,) the native levels' pressures [Pa],
            deepest first (as on_altitude_levels).
          molef: Condensate mole fraction per species, in
            rm_clouds.CLOUD_SPECIES order (missing trailing entries are 0).
          mtlx: fort.7's MTLX metallicity multiplier.
          aerosol_layers: Number of levels a cloud spans (fort.7's
            AERLAYERS).
          met_x_solar: Metallicity [x solar], selecting the condensation
            curves.
          gas_constant: Specific gas constant [J/kg/K].
          wavelength_um: (nw,) the model's wavelengths [um], ascending.
          qext_reference: If set, each native layer's tau is first
            multiplied by Q_ext at this table wavelength column (read_rm's
            cloud_qext_reference).
          asymmetry_weighting: 'scattering' or 'extinction', as emission().
          dtype: Precision of the tables and the lookup. The model refuses
            clouds whose dtype is not its provider's; the default, float32,
            is the providers' default.

        Raises:
          ValueError: If the pressures are not 1-D, finite, positive and
            descending, a mole fraction is negative or not finite or all are
            0, or the weighting is unknown.
          FileNotFoundError: If a species' Mie table is missing.
        """
        pressure = np.asarray(pressure_native_pa, float)
        if (pressure.ndim != 1 or pressure.size < 2 or
                not np.all(np.isfinite(pressure)) or not np.all(pressure > 0) or
                not np.all(np.diff(pressure) < 0)):
            raise ValueError('pressure_native_pa must be 1-D, finite, '
                             'positive and descending [Pa] (deepest first), '
                             f'not {pressure}')
        molef = [float(m) for m in molef]
        if len(molef) > len(rm_clouds.CLOUD_SPECIES) or not all(
                np.isfinite(m) and m >= 0 for m in molef):
            raise ValueError(
                f'molef must have at most {len(rm_clouds.CLOUD_SPECIES)} '
                f'finite, non-negative values, not {molef}')
        if not any(m > 0 for m in molef):
            raise ValueError(f'molef is {molef}: 0 for every species, so '
                             'there are no clouds; build the model with '
                             'clouds=None instead')
        if asymmetry_weighting not in _ASYMMETRY_WEIGHTINGS:
            raise ValueError(f'asymmetry_weighting must be one of '
                             f'{_ASYMMETRY_WEIGHTINGS}, not '
                             f'{asymmetry_weighting!r}')
        self.dtype = dtype
        self.asymmetry_weighting = asymmetry_weighting
        p_native_pa = pressure[::-1]  # top first, as rm_cloud_tau
        self._p_native_bar = p_native_pa / constants.PA_PER_BAR
        self._molef = molef
        self._rm_args = (float(gas_constant), float(mtlx),
                         int(aerosol_layers), float(met_x_solar))
        index = [c for c, m in enumerate(molef) if m > 0]
        self.species = [rm_clouds.CLOUD_SPECIES[c] for c in index]
        self._index = np.asarray(index)
        p_tab, w_tab = rm_clouds.read_mie_pressures_wavelengths(cloud_dir)
        self._table_pressure_pa = jnp.asarray(p_tab)
        ext, albedo, asymmetry, scale = [], [], [], []
        for name in self.species:
            q, pi0, gg = rm_clouds.read_mie_tables(cloud_dir, name)
            tables = clouds_lib.BinnedCloud(
                np.zeros((1, 1, 1)), np.zeros((1, 1, 1), int), q, pi0, gg,
                w_tab, name).tables_on(wavelength_um)
            ext.append(tables[0])
            albedo.append(tables[1])
            asymmetry.append(tables[2])
            scale.append(
                np.ones(pressure.size) if qext_reference is None else rm_clouds.
                native_qext_scale(p_tab, p_native_pa, q, qext_reference))
        self._tables = [
            np.asarray(np.stack(t), dtype) for t in (ext, albedo, asymmetry)
        ]
        self._qext_scale = jnp.asarray(np.stack(scale))  # (nspecies, nP)
        self.nw = self._tables[0].shape[-1]
        self.arrs = None

    def pad(self, lo, total):
        """Pads the tables along wavelength with their edge values and moves
        them to the device.

        Args:
          lo: Pixels added before the first wavelength.
          total: Padded length.

        Returns:
          The arrays to pass as __call__'s arrs (also kept in self.arrs).

        Raises:
          RuntimeError: If the clouds were already padded.
        """
        if self._tables is None:
            raise RuntimeError('this RMClouds was already padded (its host '
                               'tables are freed): build one per model')
        hi = max(total - lo - self.nw, 0)
        ext, albedo, asymmetry = (jnp.asarray(
            np.pad(t, ((0, 0), (0, 0), (lo, hi)), mode='edge')[..., :total])
                                  for t in self._tables)
        self._tables = None  # keep one copy
        self.arrs = dict(ext=ext, albedo=albedo, asymmetry=asymmetry)
        return self.arrs

    def state(self, temperature_native, altitude_native, altitude,
              pressure_pa, gravity):
        """Puts one sample's clouds on its altitude levels.

        Args:
          temperature_native: (nlat, nlon, nP) temperature [K] on the native
            levels, deepest first (the input of on_altitude_levels).
          altitude_native: (nlat, nlon, nP) the native levels' altitudes [m],
            increasing: the result of native_altitudes for temperature_native
            (on_altitude_levels returns only T and P).
          altitude: (nlev,) the sample's level altitudes [m], descending.
          pressure_pa: (nlat, nlon, nlev) pressure [Pa] on those levels.
          gravity: Gravity [m/s^2]: a scalar, or (nlat, nlon, nP) per
            native level, deepest first.

        Returns:
          A CloudState on the levels.
        """
        gravity = jnp.asarray(gravity, float)
        if gravity.ndim:
            gravity = gravity[..., ::-1]
        gas_constant, mtlx, layers, met = self._rm_args
        tau = rm_clouds.rm_cloud_tau(
            jnp.asarray(temperature_native)[..., ::-1], self._p_native_bar,
            gravity, gas_constant, self._molef, mtlx, layers,
            met)[self._index]
        tau = tau * self._qext_scale[:, None, None, :]
        z_nat = jnp.asarray(altitude_native)[..., ::-1]
        return CloudState(
            rm_clouds.remap_species(tau, z_nat, altitude),
            rm_clouds.mie_rows(pressure_pa, self._table_pressure_pa))

    def cell_sums(self, cloud_state, start, n, arrs=None):
        """The clouds' summed optics of a wavelength batch, per cell.

        Args:
          cloud_state: A CloudState from state(), or the same with a subset
            of the columns.
          start: First padded wavelength of the batch.
          n: Number of wavelengths.
          arrs: pad()'s arrays (default self.arrs). Pass them explicitly
            inside jitted functions, so they are arguments rather than
            compiled-in constants.

        Returns:
          (k_ext, k_sca, g_sum), each (nlat, nlon, nlev, n) [1/m], in
          dtype: the summed extinction, the summed scattering, and the sum
          over species of g weighted by scattering (default) or by
          extinction (asymmetry_weighting). These are the arguments of
          rt.emission.scattering_solve.

        Raises:
          RuntimeError: If arrs is None and pad() has not been called.
        """
        arrs = self.arrs if arrs is None else arrs
        if arrs is None:
            raise RuntimeError('RMClouds was called before pad(lo, total): '
                               'pad it (the retrieval models do), or pass '
                               'arrs=')
        # The state's extinction is float64 when its inputs are: cast it, so
        # the whole lookup is in dtype.
        fields = jnp.asarray(cloud_state.extinction, self.dtype)
        bins = jnp.broadcast_to(cloud_state.row, fields.shape)
        ones = jnp.ones(fields.shape, fields.dtype)
        tables = [
            lax.dynamic_slice_in_dim(arrs[k], start, n, axis=2)
            for k in ('ext', 'albedo', 'asymmetry')
        ]
        return clouds_lib.cell_optics(fields, bins, ones, ones, *tables,
                                      self.asymmetry_weighting)

    def __call__(self, cloud_state, start, n, arrs=None):
        """The clouds' optics of a wavelength batch, per cell.

        Args: as cell_sums.

        Returns:
          (extinction, albedo, asymmetry), each (nlat, nlon, nlev, n): the
          clouds' summed extinction [1/m], their single-scattering albedo
          (scattering / extinction, 0 where there is no cloud), and their
          mean asymmetry. The mean is weighted by scattering (default) or,
          with asymmetry_weighting='extinction', by extinction: then the
          gas-inclusive g0 of the solve is asymmetry * extinction /
          (gas + extinction). Add the gas to the extinction to get
          w0 = albedo * extinction / total, as the forward emission does.
        """
        k_ext, k_sca, g_sum = self.cell_sums(cloud_state, start, n, arrs)
        weight = k_sca if self.asymmetry_weighting == 'scattering' else k_ext
        albedo = k_sca / jnp.where(k_ext > 0, k_ext, 1.0)
        asymmetry = g_sum / jnp.where(weight > 0, weight, 1.0)
        return k_ext, albedo, asymmetry
