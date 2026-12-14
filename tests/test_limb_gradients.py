"""Gradients of the limb emission kernel, and of Emission3D through it.

_limb_kernel splits the wavelengths of a chunk into sub-batches. Padding the
last one with zeros made the Planck factor 0 / expm1(0), which gave NaN
gradients (the forward values were unaffected) whenever the split was uneven.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

import analytic_emission as ae
from striker import spectra
from striker.opacity import table
from striker.retrieval import emission as emission_module
from striker.retrieval import state as state_lib
from striker.retrieval.emission import Emission3D
from striker.retrieval.grid import Grid
from striker.rt import fast_transit

NLAT, NLON, NLEV, Z_TOP = 8, 16, 20, 1.2e7
T_STAR = 5000.0


def _hot(lat, lon, z):
    return (900.0 + 900.0 * np.exp(-z / 2e6) + 150.0 * np.cos(np.radians(lon)) +
            100.0 * np.sin(np.radians(lat)))


def _kernel_inputs(deck_bar=None):
    """A small transmission model and the arguments of its limb kernel."""
    lam = np.array([2e-6, 3e-6, 4.5e-6, 8e-6])
    atm = ae.atmosphere(NLAT, NLON, 12, _hot, Z_TOP)
    model = spectra.TransmissionModel(atm,
                                      ae.opacity_table(8.7e-30, lam),
                                      ae.R_STAR,
                                      dtype=np.float32).model
    deck = None
    if deck_bar is not None:
        deck = np.array([deck_bar * 1e5])
    geo = model._limb_geometry()  # pylint: disable=protected-access
    n_pairs = model.nlat * model.npair
    pref, x0 = fast_transit.limb_planck_factors(model.wl)
    args = dict(
        lnk=jnp.full((n_pairs, model.nw), -12.0, jnp.float32),
        idx=model.arrs['xing']['idx'][0],
        wts=model.arrs['xing']['wts'][0].astype(jnp.float32),
        tav=jnp.linspace(800.0, 1500.0, n_pairs, dtype=jnp.float32),
        pref=pref,
        x0=x0,
        first=jnp.asarray(geo['first']),
        # pylint: disable-next=protected-access
        area2=jnp.asarray(model._limb_areas(atm.pressure, deck)[0]),
        deck_geo=None if deck is None else jnp.asarray(geo['deck']))
    return model, atm, deck, args


def _kernel_sum(model, args, nb, sub, deck_rel=None, lnk=None, tav=None):
    out = fast_transit._limb_kernel(  # pylint: disable=protected-access
        args['lnk'] if lnk is None else lnk, None, args['idx'], args['wts'],
        args['tav'] if tav is None else tav, args['pref'], args['x0'],
        args['first'], args['area2'], deck_rel, args['deck_geo'], None,
        nl=model.nlat, nt=model.ntau, n=model.nw, nb=nb, sub=sub,
        return_rays=False)
    return jnp.sum(out)


def test_kernel_gradient_is_finite_and_the_same_for_any_sub_batches():
    """4 wavelengths in 3 sub-batches of 2 pad 2 wavelengths; the gradients
    were NaN there and are those of the unsplit kernel."""
    model, _, _, args = _kernel_inputs()

    def f(tav, lnk, nb, sub):
        return _kernel_sum(model, args, nb, sub, lnk=lnk, tav=tav)

    ref = jax.grad(f, argnums=(0, 1))(args['tav'], args['lnk'], 1, 4)
    for nb, sub in ((3, 2), (2, 2), (4, 1)):
        got = jax.grad(f, argnums=(0, 1))(args['tav'], args['lnk'], nb, sub)
        for g, r in zip(got, ref):
            assert np.isfinite(np.asarray(g)).all(), (nb, sub)
            # float32 sums in another order: compare to the largest entry.
            np.testing.assert_allclose(g, r, rtol=0,
                                       atol=1e-4 * np.abs(r).max())


def test_kernel_forward_mode_agrees_with_reverse_mode():
    """Rows with no weight carry T = 1 K, where expm1(h nu / k T) overflows;
    the forward-mode tangent of the Planck function there was inf / inf =
    NaN, which reached every output through 0 * NaN (jvp NaN, grad fine)."""
    model, _, _, args = _kernel_inputs()

    def f(tav, lnk):
        return _kernel_sum(model, args, 1, 4, lnk=lnk, tav=tav)

    primals = (args['tav'], args['lnk'])
    tangents = (jnp.ones_like(args['tav']), jnp.ones_like(args['lnk']))
    _, forward = jax.jvp(f, primals, tangents)
    reverse = sum(
        jnp.vdot(g, t)
        for g, t in zip(jax.grad(f, argnums=(0, 1))(*primals), tangents))
    assert np.isfinite(float(forward))
    np.testing.assert_allclose(float(forward), float(reverse), rtol=1e-4)


def test_kernel_gradient_through_an_opaque_deck_is_finite():
    """The deck's hit point sqrt((h + x)(c + x)) is 0 at a tangent crossing
    above the deck; its gradient was inf, and 0 * inf = NaN."""
    model, atm, deck, args = _kernel_inputs(deck_bar=1e-4)

    def f(pressure):
        # pylint: disable-next=protected-access
        deck_rel = model._limb_deck_depth(pressure, deck)
        return _kernel_sum(model, args, 1, 4, deck_rel=deck_rel)

    grad = jax.grad(f)(jnp.asarray(atm.pressure))
    assert np.isfinite(np.asarray(grad)).all()


def test_emission3d_limb_gradient_does_not_depend_on_the_memory_budget(
        monkeypatch):
    """A small budget splits the chunk into 2 sub-batches of 51 for 101
    wavelengths: 1 padded. The gradient of the limb flux was NaN in 2444 of
    2560 entries then."""
    atm = ae.atmosphere(NLAT, NLON, NLEV, _hot, Z_TOP)
    n_wl = 101
    lam = np.geomspace(2e-6, 8e-6, n_wl)
    temps = np.arange(50.0, 4001.0, 2.0)
    pressures = np.logspace(-30, 9, 79)
    sigma = 1e-30 * np.exp(np.sin(0.1 * np.arange(n_wl)))
    log_k = (np.log10(sigma)[None, None, :] +
             np.log10(pressures)[None, :, None] -
             np.log10(ae.K_B * temps)[:, None, None])
    opac = table.OpacityTable(temps, pressures, lam, log_k)
    provider = fast_transit.TableOpacity(opac.log10_kappa,
                                         opac.temperatures,
                                         opac.pressures_log10,
                                         dtype=np.float64)
    grid = Grid(atm.lat, atm.lon, atm.z.size, [0.0, 70.0],
                opac.wavelength_um, 1.0)
    state = state_lib.from_atmosphere(atm, ae.R0).astype(np.float64)
    out = []
    for budget_gb in (emission_module.WORKING_MEMORY_GB, 0.1):
        monkeypatch.setattr(emission_module, 'WORKING_MEMORY_GB', budget_gb)
        model = Emission3D(grid, ae.R_STAR, T_STAR, provider, chunk=n_wl,
                           slant_sampling=False)

        def limb_flux(temperature):
            hot = dataclasses.replace(state, temperature=temperature)
            return jnp.sum(model.model(hot).limb_ppm)

        # pylint: disable-next=protected-access
        batches = fast_transit.limb_batches(n_wl, *model._rows_shape, False,
                                            False, budget_gb)
        out.append((batches, np.asarray(jax.grad(limb_flux)(
            state.temperature))))
    (full, g_full), (split, g_split) = out
    assert full[0] * full[1] == n_wl
    assert split[0] * split[1] > n_wl
    assert np.isfinite(g_split).all()
    np.testing.assert_allclose(g_split, g_full, rtol=1e-8,
                               atol=1e-12 * np.abs(g_full).max())
