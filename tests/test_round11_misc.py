"""Red team round 11: loader items (R-5, R-7, R-8, R-9, TU-6, TU-8i).

TU-6 (user decision): read_rm is cloud-free unless asked (clouds=False by
default). The rest: warn_once keys that neither spam nor hide a much worse
case, comment headers adopted only when they fit the data, argument checks.
"""

import pytest

from striker.utils import log


@pytest.fixture(autouse=True)
def _fresh_warnings():
    log.reset_once()
    yield
    log.reset_once()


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
