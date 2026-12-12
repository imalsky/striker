"""The grid a retrieval model is built on, checked once for both models.

Grid holds what Transmission3D and Emission3D share and fix when they are
built: the latitudes and longitude columns, the number of levels, the phase
nodes, the wavelengths, the largest z_top / r_planet and the limb-arc
weights. See docs/retrievals.rst.
"""
import dataclasses

import numpy as np

from striker.retrieval import geometry
from striker.retrieval.settings import check_count
from striker.rt import geometry as rt_geometry

__all__ = ['Grid', 'check_grid']


def _frozen(values):
    """Returns a read-only float64 copy (the caller's array is not frozen)."""
    out = np.array(values, float)
    out.setflags(write=False)
    return out


# eq=False: the fields are arrays, whose == is elementwise.
@dataclasses.dataclass(frozen=True, eq=False)
class Grid:
    """The grid of a retrieval model, checked when built.

    The arrays are stored as read-only float64 copies.

    Attributes:
      lat: (nlat,) latitudes [deg], strictly ascending within [-90, 90].
      lon: (nlon,) longitude columns [deg], strictly ascending, spanning less
        than 360 deg. Transmission3D also needs them uniform and periodic
        (striker.rt.fast_transit.fine_lon).
      n_levels: Number of altitude levels of each call, an integer >= 2.
      phases_deg: (nphase,) phase nodes [deg] (0 = mid-transit, 180 =
        secondary eclipse).
      wavelength_um: (nw,) wavelengths [um], strictly ascending: the opacity
        provider's grid.
      zmax_ratio: Largest z_top / r_planet a call may use. Transmission3D
        finds its (column, level) pairs for it; both models count a call
        above it in diagnostics.top_above_zmax.
      lat_weights: Optional (nlat,) limb-arc weights [rad] (e.g.
        Gauss-Legendre, scaled to sum to pi), or None for the latitudes'
        cells.
    """
    lat: np.ndarray
    lon: np.ndarray
    n_levels: int
    phases_deg: np.ndarray
    wavelength_um: np.ndarray
    zmax_ratio: float
    lat_weights: np.ndarray | None = None

    def __post_init__(self):
        lat, lon = _frozen(self.lat), _frozen(self.lon)
        if lat.ndim != 1 or lon.ndim != 1:
            raise ValueError('lat and lon must be 1-D, not shapes '
                             f'{lat.shape} and {lon.shape}')
        rt_geometry.check_lat_lon(lat, lon)
        check_count('n_levels', self.n_levels, 2)
        phases = _frozen(np.atleast_1d(self.phases_deg))
        if phases.ndim != 1 or not phases.size or not np.all(
                np.isfinite(phases)):
            raise ValueError('phases_deg must be a non-empty 1-D list of '
                             f'finite phases [deg], not {self.phases_deg!r}')
        wl = _frozen(self.wavelength_um)
        if wl.ndim != 1 or not wl.size:
            raise ValueError('wavelength_um must be a non-empty 1-D array '
                             f'[um], not shape {wl.shape}')
        bad = np.flatnonzero(~(np.isfinite(wl) & (wl > 0)))
        if bad.size:
            raise ValueError(
                'wavelength_um must be finite and positive [um]: '
                f'{bad.size} values are not, the first is {wl[bad[0]]!r} at '
                f'index {bad[0]}')
        # The forward code's wavelengths are strictly ascending (OpacityTable
        # and the band integrals refuse others); with Doppler shifts a
        # descending grid also gives a negative pad.
        if np.any(np.diff(wl) <= 0):
            raise ValueError('wavelength_um must be strictly ascending [um], '
                             "as the forward code's are: sort it, with the "
                             "provider's wavelength axis")
        if not (np.isfinite(self.zmax_ratio) and self.zmax_ratio > 0):
            raise ValueError('zmax_ratio must be finite and positive, not '
                             f'{self.zmax_ratio!r}')
        weights = None
        if self.lat_weights is not None:
            weights = _frozen(self.lat_weights)
            geometry.check_lat_weights(weights, lat)
        for name, value in (('lat', lat), ('lon', lon),
                            ('n_levels', int(self.n_levels)),
                            ('phases_deg', phases), ('wavelength_um', wl),
                            ('zmax_ratio', float(self.zmax_ratio)),
                            ('lat_weights', weights)):
            object.__setattr__(self, name, value)


def check_grid(grid):
    """Raises TypeError unless grid is a Grid.

    Args:
      grid: The first argument of a model.

    Raises:
      TypeError: If grid is not a Grid (the models took lat, lon, n_levels,
        ... before: put those in a Grid).
    """
    if not isinstance(grid, Grid):
        raise TypeError(
            'the first argument must be a Grid(lat, lon, n_levels, '
            'phases_deg, wavelength_um, zmax_ratio, lat_weights=None), not '
            f'{type(grid).__name__}')
