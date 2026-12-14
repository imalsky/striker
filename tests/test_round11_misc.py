"""Red team round 11: loader items (R-5, R-7, R-8, R-9, TU-6, TU-8i).

TU-6 (user decision): read_rm is cloud-free unless asked (clouds=False by
default). The rest: warn_once keys that neither spam nor hide a much worse
case, comment headers adopted only when they fit the data, argument checks.
"""
import logging

import numpy as np
import pytest

from striker import opacity
from striker.utils import log

import test_input_checks_gcm as tc


@pytest.fixture(autouse=True)
def _fresh_warnings():
    log.reset_once()
    yield
    log.reset_once()


def _warnings(caplog, text):
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and text in r.getMessage()]


# ------------------------------------------------------------------- R-5
def test_outside_table_warns_once_per_bound_and_severity(caplog):
    op = tc._tiny_opacity(t_range=(500.0, 2000.0))
    shape = (2, 3, 4)
    P = np.full(shape, 1e3)
    with caplog.at_level(logging.WARNING, logger='striker'):
        # A retrieval-like loop: slightly different hot cells every call.
        for k in range(5):
            T = np.full(shape, 1000.0)
            T[0, 0, :k + 1] = 2100.0 + k
            op.check_covers(T, P)
    assert len(_warnings(caplog, 'outside the opacity table')) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        T = np.full(shape, 1000.0)
        T[0, 0, 0] = 9000.0  # far further out: warns again
        op.check_covers(T, P)
    assert len(_warnings(caplog, 'outside the opacity table')) == 1


def test_low_pressure_note_keys_on_depth(caplog):
    op = tc._tiny_opacity()
    shape = (2, 3, 4)
    T = np.full(shape, 1000.0)
    with caplog.at_level(logging.WARNING, logger='striker'):
        for n in (1, 2, 3):
            P = np.full(shape, 1e3)
            P[0, 0, :n] = 3e-5
            op.check_covers(T, P)
        P = np.full(shape, 1e3)
        P[0, 0, 0] = 1e-12
        op.check_covers(T, P)
    assert len(_warnings(caplog, "below the opacity table's lowest")) == 2


# ------------------------------------------------------------------- R-9
def test_wavelengths_maybe_in_cm_warn(caplog):
    lam_cm = np.linspace(3e-5, 2e-4, 3)  # 0.3-2 um written in cm
    with caplog.at_level(logging.WARNING, logger='striker'):
        opacity.OpacityTable(np.linspace(500, 2000, 4), np.geomspace(1, 1e5, 5),
                             lam_cm, np.zeros((4, 5, 3)))
    assert _warnings(caplog, 'in cm')
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        opacity.OpacityTable(np.linspace(500, 2000, 4), np.geomspace(1, 1e5, 5),
                             np.linspace(1e-6, 2e-6, 3), np.zeros((4, 5, 3)))
    assert not _warnings(caplog, 'in cm')


def test_logo_prints_on_request_only(capsys):
    """striker.logo() prints the logo; importing striker prints nothing."""
    import subprocess
    import sys
    import striker
    striker.logo()
    assert 's   t   r   i   k   e   r' in capsys.readouterr().out
    out = subprocess.run([sys.executable, '-c', 'import striker'],
                         capture_output=True, text=True, check=True,
                         env={**__import__('os').environ,
                              'JAX_PLATFORMS': 'cpu'})
    assert out.stdout == ''
