"""Clouds on the slanted rays of the emission disc.

With slant_sampling, each column's cells are taken where its line of sight
crosses each level. Interpolating a sharp deck there bilinearly lifts it (a
cell is cloudy if any of its four neighbouring columns is), so clouds given
as functions of (T, P) are evaluated on the sampled T and P instead:
  - a deck is cloudy exactly where the sampled pressure exceeds its top;
  - its reflected light then stays close to the slant-off value at the
    three phases tested (it was 3-6 times brighter there);
  - array clouds, and every cloud with slant_sampling=False, keep the
    previous samples bit for bit;
  - a cloud function that is not pointwise is refused.
"""
import dataclasses

import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.atmosphere import clouds
from striker.rt import emission

LAM = np.array([2e-6, 2.00001e-6])
DECK_TOP_BAR = 0.05
PHASES = (110.0, 150.0, 180.0)
# Reflected light, slant on over slant off, on this grid at these three
# phases: 0.88-1.08 with the deck evaluated on the sampled cells, 3.0-6.0
# with it interpolated.
REFLECTED_RATIO_RANGE = (0.75, 1.33)


def _day_night(lat, lon, z):
    return (1000.0 + 600.0 * np.cos(np.radians(lon)) *
            np.cos(np.radians(lat)) + 300.0 * np.exp(-z / 2e6))


@pytest.fixture(scope='module')
def atm():
    return ae.atmosphere(12, 24, 30, _day_night, 1.2e7)


@pytest.fixture(scope='module')
def opac():
    return ae.opacity_table(8.7e-30, LAM)


def _deck():
    return clouds.gray_deck(DECK_TOP_BAR, albedo=0.7, asymmetry=0.3)


def _setup(atm, opac, cloud_list, phase, slant=True):
    return emission.setup(atm,
                          opac,
                          ae.R_STAR,
                          ae.T_STAR,
                          phase,
                          orbital_distance=ae.ORBIT,
                          emitting_radius='top',
                          clouds=cloud_list,
                          slant_sampling=slant,
                          verbose=False)


@pytest.mark.parametrize('phase', PHASES)
def test_deck_on_sampled_pressure(atm, opac, phase):
    """The deck is cloudy exactly where the sampled P exceeds its top.

    An empty BinnedCloud comes first (prepare() drops it, so the rows
    shift), and an array cloud with a function albedo factor last.
    """
    P = np.asarray(atm.pressure, float)
    shape = P.shape
    empty = clouds.BinnedCloud(np.zeros(shape), np.zeros(shape, int),
                               np.zeros((0, 2)), np.zeros((0, 2)),
                               np.zeros((0, 2)), np.array([1.0, 3.0]))
    haze = np.broadcast_to(np.linspace(0.0, 1e-6, shape[-1]), shape)
    mixed = clouds.Cloud(haze,
                         albedo=0.5,
                         albedo_field=lambda T, P: 1.0 - 1e-4 * np.asarray(T),
                         name='mixed')
    st = _setup(atm, opac, [empty, _deck(), mixed], phase)
    T_s = st.ray(np.asarray(atm.temperature, float))
    P_s = st.ray(P, log_space=True)
    fields = np.asarray(st.clouds.fields)
    assert st.clouds.names[1:] == ['mixed']
    np.testing.assert_array_equal(fields[0] > 0,
                                  P_s > DECK_TOP_BAR * 1e5)
    # The array field is still interpolated; its function factor is not.
    np.testing.assert_array_equal(fields[1], st.ray(haze))
    np.testing.assert_array_equal(st.clouds.albedo_scale[1],
                                  1.0 - 1e-4 * T_s)
    np.testing.assert_array_equal(st.clouds.asymmetry_scale[1],
                                  np.ones(T_s.shape))


@pytest.mark.parametrize('phase', PHASES)
def test_deck_reflection_slant_on_near_off(atm, opac, phase):
    """Slanting the rays moves a deck's reflected light by tens of %, not
    by a factor of several."""

    def reflected(slant):
        r = spectra.emission(atm,
                             opac,
                             ae.R_STAR,
                             ae.T_STAR,
                             phase=phase,
                             orbital_distance=ae.ORBIT,
                             emitting_radius='top',
                             clouds=[_deck()],
                             slant_sampling=slant,
                             verbose=False)
        return float(np.asarray(r.reflected_flux)[0])

    ratio = reflected(True) / reflected(False)
    lo, hi = REFLECTED_RATIO_RANGE
    assert lo <= ratio <= hi, f'slant on / off reflected light {ratio:.3f}'


def test_slant_off_and_array_clouds_unchanged(atm, opac):
    """Slant off keeps each column's own grid values; array clouds keep
    their bilinear samples.

    P is scaled so it is not exp(log P) bit for bit: a deck or haze
    evaluated on the sampled P would differ from the grid values in some
    cells.
    """
    atm = dataclasses.replace(atm,
                              pressure=np.asarray(atm.pressure, float) *
                              1.0001)
    T = np.asarray(atm.temperature, float)
    P = np.asarray(atm.pressure, float)
    callables = [_deck(), clouds.power_law_haze(1e-27, albedo=0.9)]
    st = _setup(atm, opac, callables, 180.0, slant=False)
    grid = clouds.prepare(callables, T, P, opac.wavelength_um)
    np.testing.assert_array_equal(st.clouds.fields, grid.fields[:, :,
                                                                st.vis])
    field = clouds.Cloud(np.asarray(grid.fields[1]), name='array haze')
    st = _setup(atm, opac, [field], 150.0)
    np.testing.assert_array_equal(st.clouds.fields[0], st.ray(field.field))


def test_cloud_function_must_be_pointwise(atm, opac):
    """A cloud function that ignores its cells' shape is refused."""
    grid_field = np.full(np.shape(atm.temperature), 1e-6)
    fixed = clouds.Cloud(lambda T, P: grid_field, name='fixed')
    with pytest.raises(ValueError, match='pointwise'):
        _setup(atm, opac, [fixed], 180.0)


@pytest.mark.parametrize('what', ['field', 'albedo_field'])
def test_cloud_function_filling_by_index_is_refused(atm, opac, what):
    """A function that fills columns by grid index gives the sampled cells'
    shape, so the shape check passed, but its values landed on the wrong
    columns: reflected light was 0.002-0.2 times the array cloud's."""

    def by_index(T, P):
        out = np.zeros_like(T)
        out[:, T.shape[1] // 2:, 10:] = 3e-6 if what == 'field' else 0.5
        return out

    if what == 'field':
        patchy = clouds.Cloud(by_index, name='patchy', albedo=0.8)
    else:
        patchy = clouds.Cloud(np.full(np.shape(atm.temperature), 1e-6),
                              name='patchy', albedo=0.8,
                              albedo_field=by_index)
    with pytest.raises(ValueError, match='not pointwise'):
        _setup(atm, opac, [patchy], 180.0)


@pytest.mark.parametrize('phase', [180.0, 30.0])
@pytest.mark.parametrize('kind', ['mean', 'max'])
def test_cloud_function_using_statistics_of_its_cells_is_refused(
        atm, opac, kind, phase):
    """With slant on a function gets only the visible columns, so one of
    their statistics changes with phase: reflected light was 0.73-0.79
    (mean) and up to 1.94 (max) times that of the grid-wide cloud. The
    reverse-order and every-other-column tests passed them."""
    field = {
        'mean': lambda T, P: 2e-7 * np.exp((T - T.mean()) / T.std()) *
                (P > 1e3),
        'max': lambda T, P: 3e-7 * (T / T.max())**4 * (P > 1e3),
    }[kind]
    relative = clouds.Cloud(field, name='relative', albedo=0.8)
    with pytest.raises(ValueError, match='not pointwise'):
        _setup(atm, opac, [relative], phase)


@pytest.mark.parametrize('kind', ['latitude mean', 'ray max', 'level index'])
def test_cloud_function_reading_along_latitude_or_the_ray_is_refused(
        atm, opac, kind):
    """Evaluating each column alone catches reads across columns only: a
    statistic over latitudes or along the ray, or a fill by level index,
    still changed with phase and passed."""
    field = {
        'latitude mean': lambda T, P: 1e-7 * T / T.mean(axis=0, keepdims=True),
        'ray max': lambda T, P: 1e-7 * T / T.max(axis=-1, keepdims=True),
        'level index': lambda T, P: np.where(
            np.arange(T.shape[-1]) >= 10, 1e-7, 0.0) * np.ones_like(T),
    }[kind]
    cloud = clouds.Cloud(field, name='nonlocal', albedo=0.8)
    with pytest.raises(ValueError, match='another order'):
        _setup(atm, opac, [cloud], 180.0)
