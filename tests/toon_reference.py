"""two_stream's solve in 400-digit decimal arithmetic, one column at a time.

A line-by-line port of striker.rt.two_stream.two_stream: the same clips, the same block tridiagonal system and
Thomas sweep, the same source-function recursion. It is the known answer for the float32 scattering kernels
(test_scatter_cuda.py), where float64 two_stream itself loses digits. two_stream caps the growing exponential at
exp(35) and takes a series at lambda mu = 1; exact=True caps it at exp(200) instead, which changes the Toon
solution by less than exp(-200) and still leaves the system 200 digits of room, and takes no series.
"""
import decimal

D = decimal.Decimal
decimal.getcontext().prec = 400
DTAU_MIN, DTAU_MAX, DTAU_SLOPE_MAX, DTAU_MAX_SCATTERING = D('1e-8'), D(30), D('1e30'), D('1e6')
W0_MAX = 1 - D('1e-6')
PI = D('3.141592653589793238462643383279502884197169399375105820974944592307816406286')
H, C, K_B = D('6.62607015e-34'), D('2.99792458e8'), D('1.380649e-23')
MU_1 = D('0.5')


def planck(wavelength, temperature):
    """B_nu at a wavelength [m] and a temperature [K]."""
    nu = C / D(wavelength)
    x = H * nu / (K_B * max(D(temperature), D(1)))
    return 2 * H * nu**3 / C**2 * (-x).exp() / (1 - (-x).exp())


def thermal(dtau, co_albedo, g0, temperature, wavelength, delta_eddington=True, exact=False):
    """two_stream's thermal_intensity for one column (sequences of floats, top first)."""
    n = len(dtau)
    dtau = [D(float(v)) for v in dtau]
    w0 = [min(1 - D(float(v)), W0_MAX) for v in co_albedo]
    g0 = [min(max(D(float(v)), D(-1)), D(1)) for v in g0]
    if delta_eddington:
        for k in range(n):
            f = g0[k] * g0[k] if g0[k] > 0 else D(0)
            dtau[k], w0[k], g0[k] = (dtau[k] * (1 - w0[k] * f), w0[k] * (1 - f) / (1 - w0[k] * f),
                                     g0[k] / (1 + g0[k]) if g0[k] > 0 else g0[k])
    slope = [min(max(v, DTAU_MIN), DTAU_SLOPE_MAX) for v in dtau]
    dtau = [min(max(v, DTAU_MIN), DTAU_MAX_SCATTERING if w > 0 else DTAU_MAX) for v, w in zip(dtau, w0)]
    temps = [D(float(v)) for v in temperature]
    iface = [temps[0]] + [(temps[k] + temps[k + 1]) / 2 for k in range(n - 1)] + [temps[-1]]
    b0 = [planck(wavelength, v) for v in iface]
    b1 = [(b0[k + 1] - b0[k]) / slope[k] for k in range(n)]

    y1 = [2 - w * (1 + g) for w, g in zip(w0, g0)]
    y2 = [w * (1 - g) for w, g in zip(w0, g0)]
    lam = [abs(a * a - b * b).sqrt() for a, b in zip(y1, y2)]
    gamma = [b / (a + l) for a, b, l in zip(y1, y2, lam)]
    temp_e = [(-l * d).exp() for l, d in zip(lam, dtau)]
    exp_p = [min(l * d, D(200 if exact else 35)).exp() for l, d in zip(lam, dtau)]
    exp_n = [1 / v for v in exp_p]
    e1 = [p + gm * t for p, gm, t in zip(exp_p, gamma, temp_e)]
    e2 = [p - gm * t for p, gm, t in zip(exp_p, gamma, temp_e)]
    e3 = [gm * p + t for p, gm, t in zip(exp_p, gamma, temp_e)]
    e4 = [gm * p - t for p, gm, t in zip(exp_p, gamma, temp_e)]

    temp_gamma = [1 / (a + b) for a, b in zip(y1, y2)]
    damping = ((-dtau[-1]).exp() - 1)**2
    b1_cp = list(b1)
    b1_cp[-1] *= damping
    two_pi_mu = 2 * PI * MU_1
    cp = [(b0[k] + b1_cp[k] * temp_gamma[k]) * two_pi_mu for k in range(n)]
    cm = [(b0[k] - b1_cp[k] * temp_gamma[k]) * two_pi_mu for k in range(n)]
    delta_b = [b0[k + 1] - b0[k] for k in range(n)]
    delta_b[-1] *= damping
    cpb = [cp[k] + delta_b[k] * two_pi_mu for k in range(n)]
    cmb = [cm[k] + delta_b[k] * two_pi_mu for k in range(n)]

    m = 2 * n
    A, B, Dg, E = [D(0)] * m, [D(0)] * m, [D(0)] * m, [D(0)] * m
    B[0], Dg[0], E[0] = gamma[0] + 1, gamma[0] - 1, -cm[0]
    for j in range(n - 1):
        odd, even = 2 * j + 1, 2 * (j + 1)
        A[odd] = (e1[j] + e3[j]) * (gamma[j + 1] - 1)
        B[odd] = (e2[j] + e4[j]) * (gamma[j + 1] - 1)
        Dg[odd] = 2 * (1 - gamma[j + 1]**2)
        E[odd] = (gamma[j + 1] - 1) * (cp[j + 1] - cpb[j]) + (1 - gamma[j + 1]) * (cmb[j] - cm[j + 1])
        A[even] = 2 * (1 - gamma[j]**2)
        B[even] = (e1[j] - e3[j]) * (gamma[j + 1] + 1)
        Dg[even] = (e1[j] + e3[j]) * (gamma[j + 1] - 1)
        E[even] = e3[j] * (cp[j + 1] - cpb[j]) + e1[j] * (cmb[j] - cm[j + 1])
    rest = (b0[-1] - b0[-2]) - delta_b[-1]
    A[-1], B[-1], Dg[-1], E[-1] = e1[-1], e2[-1], D(0), rest * two_pi_mu

    AS, DS = [D(0)] * m, [D(0)] * m
    AS[-1], DS[-1] = A[-1] / B[-1], E[-1] / B[-1]
    for i in range(m - 2, -1, -1):
        x = 1 / (B[i] - Dg[i] * AS[i + 1])
        AS[i], DS[i] = A[i] * x, (E[i] - Dg[i] * DS[i + 1]) * x
    Y = [DS[0]]
    for i in range(1, m):
        Y.append(DS[i] - AS[i] * Y[-1])
    y_1, y_2 = Y[0::2], Y[1::2]

    up = 2 * PI * ((D(0) if dtau[-1] <= DTAU_MIN else b1[-1]) * damping + b0[-1])
    for k in range(n - 1, -1, -1):
        source_g = (y_1[k] + y_2[k]) * (1 / MU_1 - lam[k])
        source_h = (y_1[k] - y_2[k]) * gamma[k] * (1 / MU_1 + lam[k])
        alpha_1 = 2 * PI * (b0[k] + b1_cp[k] * (temp_gamma[k] - MU_1))
        alpha_2 = 2 * PI * (b1[k] + w0[k] * (b1_cp[k] - b1[k]))
        e_mu = (-dtau[k]).exp()
        x = lam[k] - 1
        if not exact and abs(x) < D('1e-6'):
            growing = source_g * dtau[k] * (1 + x * dtau[k] / 2)
        else:
            growing = source_g / x * (exp_p[k] * e_mu - 1)
        source = (growing + source_h / (lam[k] + 1) * (1 - exp_n[k] * e_mu) + alpha_1 * (1 - e_mu) + alpha_2 *
                  (1 - e_mu - dtau[k] * e_mu))
        up = up * e_mu + source
    return abs(up / 2) / PI, max(b0)


def reflected(dtau, co_albedo, g0, mu_0, delta_eddington=True):
    """two_stream's upward reflected flux at the top over pi x flux_surface_quad x pi, for one column.

    A port of two_stream._shortwave_system and of the flux it reads from the solution, with its literals of
    sqrt(3). max(result, 0) x incident_frac x B_star (r_star / orb_sep)^2 is two_stream's reflected_intensity.
    """
    n = len(dtau)
    dtau = [D(float(v)) for v in dtau]
    w0 = [min(1 - D(float(v)), W0_MAX) for v in co_albedo]
    g0 = [min(max(D(float(v)), D(-1)), D(1)) for v in g0]
    if delta_eddington:
        for k in range(n):
            f = g0[k] * g0[k] if g0[k] > 0 else D(0)
            dtau[k], w0[k], g0[k] = (dtau[k] * (1 - w0[k] * f), w0[k] * (1 - f) / (1 - w0[k] * f),
                                     g0[k] / (1 + g0[k]) if g0[k] > 0 else g0[k])
    dtau = [min(max(v, DTAU_MIN), DTAU_MAX_SCATTERING if w > 0 else DTAU_MAX) for v, w in zip(dtau, w0)]
    mu = D(float(mu_0))
    taucs = [D(0)]
    for v in dtau:
        taucs.append(taucs[-1] + v)
    half_root3, root3 = D('0.86602540378'), D('1.73205')
    y1 = [half_root3 * (2 - w * (1 + g)) for w, g in zip(w0, g0)]
    y2 = [half_root3 * w * (1 - g) for w, g in zip(w0, g0)]
    y3 = [(1 - root3 * mu * g) / 2 for g in g0]
    y4 = [1 - v for v in y3]
    lam = [abs(a * a - b * b).sqrt() for a, b in zip(y1, y2)]
    gamma = [b / (a + l) for a, b, l in zip(y1, y2, lam)]
    t = [(-l * d).exp() for l, d in zip(lam, dtau)]
    e1 = [1 + gm * v for gm, v in zip(gamma, t)]
    e2 = [1 - gm * v for gm, v in zip(gamma, t)]
    e3 = [gm + v for gm, v in zip(gamma, t)]
    e4 = [gm - v for gm, v in zip(gamma, t)]
    cp, cpb, cm, cmb = [], [], [], []
    for k in range(n):
        denom = lam[k]**2 - 1 / mu**2
        denom = denom if denom != 0 else D(1)
        plus = w0[k] * ((y1[k] - 1 / mu) * y3[k] + y4[k] * y2[k]) / denom
        minus = w0[k] * ((y1[k] + 1 / mu) * y4[k] + y2[k] * y3[k]) / denom
        top, bottom = (-taucs[k] / mu).exp(), (-(taucs[k] + dtau[k]) / mu).exp()
        cp.append(plus * top)
        cpb.append(plus * bottom)
        cm.append(minus * top)
        cmb.append(minus * bottom)
    m = 2 * n
    A, B, Dg, E = [D(0)] * m, [D(0)] * m, [D(0)] * m, [D(0)] * m
    B[0], Dg[0], E[0] = e1[0], -e2[0], -cm[0]
    for j in range(n - 1):
        odd, even = 2 * j + 1, 2 * (j + 1)
        A[odd] = e2[j + 1] * e1[j] - e3[j] * e4[j + 1]
        B[odd] = e2[j] * e2[j + 1] - e4[j + 1] * e4[j]
        Dg[odd] = e1[j + 1] * e4[j + 1] - e3[j + 1] * e2[j + 1]
        E[odd] = e2[j + 1] * (cp[j + 1] - cpb[j]) + (cmb[j] - cm[j + 1]) * e4[j + 1]
        A[even] = e2[j] * e3[j] - e1[j] * e4[j]
        B[even] = e1[j] * e1[j + 1] - e3[j + 1] * e3[j]
        Dg[even] = e3[j] * e4[j + 1] - e1[j] * e2[j + 1]
        E[even] = e3[j] * (cp[j + 1] - cpb[j]) + e1[j] * (cmb[j] - cm[j + 1])
    A[-1], B[-1], Dg[-1], E[-1] = e1[-1], e2[-1], D(0), -cpb[-1]
    AS, DS = [D(0)] * m, [D(0)] * m
    AS[-1], DS[-1] = A[-1] / B[-1], E[-1] / B[-1]
    for i in range(m - 2, -1, -1):
        x = 1 / (B[i] - Dg[i] * AS[i + 1])
        AS[i], DS[i] = A[i] * x, (E[i] - Dg[i] * DS[i + 1]) * x
    y_0 = DS[0]
    y_1 = DS[1] - AS[1] * y_0
    return y_0 * e3[0] - y_1 * e4[0] + cp[0]
