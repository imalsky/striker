"""Transmission3D with Roman & Rauscher clouds: the clouds' extinction added
to the gas's on the limb, against the forward Transit3D given the same clouds
(placed by the same functions), under jit, vmap and lax.map, through
reverse-mode gradients of RMClouds.state, and the argument checks."""
import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from striker.atmosphere import clouds as clouds_lib
from striker.atmosphere import rm_clouds
from striker.retrieval import AtmosphereState, DopplerSettings, Transmission3D
from striker.retrieval import clouds as rclouds
from striker.retrieval import depth_ppm
from striker.rt import fast_transit
from test_retrieval_clouds import (GAS_CONSTANT, LAYERS, MET, MTLX,  # noqa
                                   QEXT_REFERENCE, mie_dir, ref)
from test_retrieval_transmission import (LAT, LON, R_P, R_STAR, _state,
                                         _table)

GRAVITY = 6.0  # m/s^2
NW = 4
WAVELENGTH_UM = 0.5 * np.exp(np.arange(NW) * np.log(4.0) / (NW - 1))
Z_TOP = 4.0e6
NLEV = 10
PHASES = (-10.0, 0.0, 10.0)


def _native(ref, nlat, nlon):
    """Native columns, deepest level first: (temperature [K], altitude [m]).

    Hot columns whose temperature varies with longitude, on the reference's
    native levels, so that several species condense.
    """
    lon = np.radians(np.arange(nlon) * 360.0 / nlon)
    profile = ref['T'][0, 0][::-1]
    temperature = (profile[None, None] * (1.0 + 0.1 * np.cos(lon))[None, :,
                                                                    None] *
                   np.ones((nlat, 1, 1)))
    altitude = np.broadcast_to(ref['z_nat'][0, 0][::-1],
                               temperature.shape).copy()
    return temperature, altitude


def _clouds(ref, mie_dir):
    return rclouds.RMClouds(mie_dir,
                            ref['p_bar'][::-1] * 1e5,
                            ref['molef'],
                            MTLX,
                            LAYERS,
                            MET,
                            GAS_CONSTANT,
                            WAVELENGTH_UM,
                            qext_reference=QEXT_REFERENCE,
                            dtype=np.float64)


def _model(ref, mie_dir, lon=LON, doppler=None, with_clouds=True, chunk=NW):
    table, t_nodes, logp = _table(nw=NW)
    opacity = fast_transit.TableOpacity(table,
                                        t_nodes,
                                        logp,
                                        dtype=np.float64)
    return Transmission3D(
        LAT,
        lon,
        NLEV,
        R_STAR,
        PHASES,
        WAVELENGTH_UM,
        opacity,
        1.2 * Z_TOP / R_P,
        chunk=chunk,
        dtype=np.float64,
        doppler=DopplerSettings() if doppler is None else doppler,
        clouds=_clouds(ref, mie_dir) if with_clouds else None)


def _cloud_state(ref, model, state, native_scale=1.0):
    temperature, altitude = _native(ref, model.nlat, model.nlon)
    return model.clouds.state(native_scale * temperature, altitude,
                              state.altitude, state.pressure_pa, GRAVITY)


def test_clouds_equal_the_forward_transit_with_the_same_clouds(ref, mie_dir):
    """The depth with RM clouds equals Transit3D's (shell='linear',
    kappa_blend='linear', no latitude drift) given the same clouds, to rtol
    1e-10 at three phases and four wavelengths.

    The forward clouds are BinnedClouds built from the cloud state and the
    Mie tables, put on the cells by clouds.prepare, a different route from
    RMClouds' own.
    """
    model = _model(ref, mie_dir)
    state = _state(NLEV, z_top=Z_TOP)
    cloud_state = _cloud_state(ref, model, state)
    got = np.asarray(depth_ppm(model.model(state, cloud_state=cloud_state)))
    clear = np.asarray(depth_ppm(_model(ref, mie_dir, with_clouds=False).model(
        state)))
    # The clouds matter (the opaque core is most of the depth, and they
    # change the rest by 0.3 to 0.9 %), so an error in them would show.
    assert np.abs(got / clear - 1).min() > 2e-3
    forward_clouds = [
        clouds_lib.BinnedCloud(np.asarray(cloud_state.extinction[i]),
                               np.asarray(cloud_state.row),
                               *rm_clouds.read_mie_tables(mie_dir, name),
                               ref['w_tab'], name)
        for i, name in enumerate(model.clouds.species)
    ]
    arrays = clouds_lib.prepare(forward_clouds, state.temperature,
                                state.pressure_pa, WAVELENGTH_UM)
    table, t_nodes, logp = _table(nw=NW)
    opacity = fast_transit.TableOpacity(table,
                                        t_nodes,
                                        logp,
                                        dtype=np.float64)
    for k, phase in enumerate(PHASES):
        forward = fast_transit.Transit3D(LAT,
                                         LON,
                                         np.asarray(state.altitude),
                                         R_P,
                                         R_STAR, [phase],
                                         WAVELENGTH_UM,
                                         opacity,
                                         dtype=np.float64,
                                         shell='linear',
                                         kappa_blend='linear',
                                         latitude_drift=False)
        want = np.asarray(
            forward.depth(state.temperature,
                          state.pressure_pa,
                          clouds=(arrays.fields, arrays.bins,
                                  arrays.ext)))[0]
        np.testing.assert_allclose(got[k], want, rtol=1e-10)


def test_still_doppler_keeps_the_clouds(ref, mie_dir):
    """With zero winds and no rotation, mode 'exact' gives the numbers of no
    Doppler shift (rtol 1e-10): the clouds are not shifted, so the shift
    path must keep them. Without wind and rotation the speed used to be a
    scalar 0, which failed with a broadcasting error."""
    state = _state(NLEV, z_top=Z_TOP)
    model = _model(ref, mie_dir)
    cloud_state = _cloud_state(ref, model, state)
    still = _model(ref, mie_dir,
                   doppler=DopplerSettings('exact', wind=False,
                                           rotation=False))
    want = depth_ppm(model.model(state, cloud_state=cloud_state))
    np.testing.assert_allclose(
        depth_ppm(still.model(state, cloud_state=cloud_state)), want,
        rtol=1e-10)


def test_jit_vmap_and_lax_map_equal_an_eager_call(ref, mie_dir):
    """Samples with different temperatures give the eager numbers (rtol
    1e-12) when mapped with vmap, lax.map and jit(vmap), the padded arrays
    passed as arguments."""
    model = _model(ref, mie_dir)
    state = _state(NLEV, z_top=Z_TOP)
    scales = (1.0, 0.8)
    states = [
        AtmosphereState(s * state.temperature, state.pressure_pa,
                        state.vel_ew, state.vel_ns, state.altitude,
                        state.r_planet) for s in scales
    ]
    cloud_states = [_cloud_state(ref, model, st, s)
                    for st, s in zip(states, scales)]
    stack = lambda items: jax.tree_util.tree_map(  # noqa: E731
        lambda *a: jnp.stack(a), *items)
    batch = (stack(states), stack(cloud_states))

    def call(s, c, arrs, cloud_arrs):
        return model.model(s, arrs=arrs, cloud_state=c, cloud_arrs=cloud_arrs)

    arrays = (model.arrs, model.cloud_arrs)
    eager = [call(s, c, *arrays) for s, c in zip(states, cloud_states)]
    mapped = (jax.vmap(call, in_axes=(0, 0, None, None)),
              lambda *a: jax.lax.map(lambda sc: call(*sc, *a[2:]),
                                     (a[0], a[1])),
              jax.jit(jax.vmap(call, in_axes=(0, 0, None, None))))
    for fn in mapped:
        got = fn(*batch, *arrays)
        for i, expected in enumerate(eager):
            np.testing.assert_allclose(got.sector_area[i],
                                       expected.sector_area,
                                       rtol=1e-12,
                                       atol=1e-12 * expected.sector_area.max())
    # The samples differ, so the batch axis is really mapped.
    assert np.abs(eager[0].sector_area / eager[1].sector_area - 1).max() > 1e-3


@pytest.mark.parametrize('name', ['temperature', 'ln_pressure',
                                  'altitude_scale', 'native_scale'])
def test_gradients_through_the_cloud_state_match_finite_differences(
        ref, mie_dir, name):
    """Reverse-mode gradients of the sector and level areas (ppm of the
    stellar disc) with respect to the temperature, ln pressure, an altitude
    scale and the native temperatures' scale agree with central differences
    (jax.test_util.check_grads, order 1, float64) and are finite and not all
    zero. The clouds are recomputed from the sample in the function
    (RMClouds.state), so the gradients pass through the condensation, the
    remap onto the levels and the Mie rows."""
    model = _model(ref, mie_dir, lon=fast_transit.fine_lon(30.0))
    state = _state(NLEV, z_top=Z_TOP, lon=model.lon)
    temperature, altitude = _native(ref, model.nlat, model.nlon)
    base = dict(temperature=state.temperature,
                ln_pressure=jnp.log(state.pressure_pa),
                altitude_scale=jnp.asarray(1.0),
                native_scale=jnp.asarray(1.0))

    def f(x):
        a = {**base, name: x}
        s = AtmosphereState(a['temperature'], jnp.exp(a['ln_pressure']),
                            state.vel_ew, state.vel_ns,
                            a['altitude_scale'] * state.altitude,
                            state.r_planet)
        c = model.clouds.state(a['native_scale'] * temperature, altitude,
                               s.altitude, s.pressure_pa, GRAVITY)
        res = model.model(s, cloud_state=c)
        return 1e6 * res.sector_area, 1e6 * res.level_area

    out, vjp = jax.vjp(f, base[name])
    grad = np.asarray(vjp(jax.tree_util.tree_map(jnp.ones_like, out))[0])
    assert np.all(np.isfinite(grad)), f'{np.isnan(grad).sum()} NaN in grad'
    assert np.abs(grad).max() > 0
    jax.test_util.check_grads(f, (base[name],),
                              order=1,
                              modes=['rev'],
                              atol=1e-6,
                              rtol=1e-5)


def test_clouds_are_checked_at_construction_and_at_the_call(ref, mie_dir):
    """The model refuses clouds on another number of wavelengths, a
    cloud_state given to a model without clouds or missing from one with
    clouds, and a cloud_state of the wrong shape, each with a message that
    names the fix."""
    table, t_nodes, logp = _table(nw=NW)
    opacity = fast_transit.TableOpacity(table,
                                        t_nodes,
                                        logp,
                                        dtype=np.float64)
    short = rclouds.RMClouds(mie_dir,
                             ref['p_bar'][::-1] * 1e5,
                             ref['molef'],
                             MTLX,
                             LAYERS,
                             MET,
                             GAS_CONSTANT,
                             WAVELENGTH_UM[:3],
                             dtype=np.float64)
    with pytest.raises(ValueError, match='clouds have 3'):
        Transmission3D(LAT,
                       LON,
                       NLEV,
                       R_STAR,
                       PHASES,
                       WAVELENGTH_UM,
                       opacity,
                       0.1,
                       dtype=np.float64,
                       clouds=short)
    model = _model(ref, mie_dir)
    clear = _model(ref, mie_dir, with_clouds=False)
    state = _state(NLEV, z_top=Z_TOP)
    cloud_state = _cloud_state(ref, model, state)
    with pytest.raises(ValueError, match='the model has clouds'):
        model.model(state)
    with pytest.raises(ValueError, match='without clouds'):
        clear.model(state, cloud_state=cloud_state)
    bad = rclouds.CloudState(cloud_state.extinction[:1], cloud_state.row)
    with pytest.raises(ValueError, match='cloud_state.extinction'):
        model.model(state, cloud_state=bad)
