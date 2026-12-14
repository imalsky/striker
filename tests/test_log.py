"""Tests for striker.log, the module all messages go through."""
import asyncio
import contextlib
import importlib
import io
import logging
import threading

import numpy as np
import pytest

import striker
from striker import spectra
from striker.rt import emission as emission_lib
from striker.rt import fast_transit as ft
from striker.utils import log

import analytic_emission as ae
import conftest
from test_plotting_maps import _close_figures


def test_set_level_takes_names_and_ints():
    """Checks set_level accepts level names and ints, and returns the old."""
    logger = logging.getLogger('striker')
    previous = log.set_level('warning')
    try:
        assert logger.level == logging.WARNING
        assert log.set_level(logging.DEBUG) == logging.WARNING
        assert logger.level == logging.DEBUG
        assert striker.set_log_level is log.set_level
    finally:
        log.set_level(previous)
    for bad in ('LOUD', None, True, 2.5, -5, 10**9):
        with pytest.raises(ValueError, match='level'):
            log.set_level(bad)


def test_at_level_restores_the_level():
    """Checks at_level acts inside the block only, even on error.

    Raising the level doesn't touch the logger (a contextvar filter does
    it); lowering it lowers the logger while the block runs.
    """
    logger = logging.getLogger('striker')
    before = logger.level
    probe = log.get_logger('test_at_level')
    with log.at_level('ERROR'):
        assert logger.level == before
        assert not log._STATE.passes(logging.WARNING)  # pylint: disable=protected-access
    assert logger.level == before
    with pytest.raises(RuntimeError):
        with log.at_level('DEBUG'):
            assert probe.isEnabledFor(logging.DEBUG)
            raise RuntimeError
    assert logger.level == before


def test_module_warnings_reach_caplog(caplog):
    """Checks a module's warning propagates (to pytest's root handler)."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        ft.fine_lon(50.0)
    (record,) = caplog.records
    assert record.name == 'striker.rt.fast_transit'
    assert record.levelno == logging.WARNING
    assert 'does not divide 360' in record.getMessage()
    caplog.clear()
    with log.at_level('ERROR'):
        ft.fine_lon(50.0)
    assert not caplog.records


def test_warn_once():
    """Checks warn_once shows a message once, until reset_once."""
    logger = log.get_logger('test_warn_once')
    assert logger.name == 'striker.test_warn_once'
    seen = []
    handler = logging.Handler()
    handler.emit = seen.append
    logger.addHandler(handler)
    try:
        with log.at_level('ERROR'):  # Not shown, so not used up.
            log.warn_once(logger, 'x = %d', 1)
        for _ in range(2):
            log.warn_once(logger, 'x = %d', 1)
        log.warn_once(logger, 'x = %d', 2)
        log.reset_once()
        log.warn_once(logger, 'x = %d', 1)
    finally:
        logger.removeHandler(handler)
    assert [r.getMessage() for r in seen] == ['x = 1', 'x = 2', 'x = 1']


def test_default_handler_format_and_no_duplicates():
    """Checks the stderr handler's format, and that re-imports add none."""
    logger = logging.getLogger('striker')
    importlib.reload(log)
    importlib.reload(log)
    (handler,) = logger.handlers
    fmt = handler.formatter.format
    info = logging.LogRecord('striker.x', logging.INFO, '', 0, 'a\nb', None,
                             None)
    assert fmt(info) == '[striker] a\n[striker] b'
    warn = logging.LogRecord('striker.x', logging.WARNING, '', 0, 'c', None,
                             None)
    assert fmt(warn) == '[striker] warning: c'
    # Quiet while the root logger has handlers (as under pytest).
    assert logging.getLogger().handlers and not handler.filter(warn)


def test_verbose_controls_the_info_message(atm, low, caplog):
    """Checks transmission's timing line is logged with verbose=True only."""

    def infos():
        """The INFO records so far (warnings about the inputs aside)."""
        return [r for r in caplog.records if r.levelno == logging.INFO]

    with caplog.at_level(logging.INFO, logger='striker'):
        spectra.transmission(atm, low, conftest.R_STAR, verbose=False)
        assert not infos()
        spectra.transmission(atm, low, conftest.R_STAR, verbose=True)
    (record,) = infos()
    assert 'wavelengths' in record.getMessage()


def test_warn_once_key_merges_changing_messages(caplog):
    """Checks warn_once(key=) shows a message with changing numbers once."""
    logger = log.get_logger('striker.test_key')
    with caplog.at_level(logging.WARNING, logger='striker'):
        log.warn_once(logger, 'n = %d', 1, key='n')
        log.warn_once(logger, 'n = %d', 2, key='n')
    assert [r.getMessage() for r in caplog.records] == ['n = 1']


def test_level_names_work_without_python_311_api(monkeypatch):
    """Checks set_level parses names without logging.getLevelNamesMapping."""
    monkeypatch.delattr(logging, 'getLevelNamesMapping', raising=False)
    previous = striker.set_log_level('warning')
    try:
        assert log.get_logger('striker').level == logging.WARNING
        with pytest.raises(ValueError, match='unknown log level'):
            striker.set_log_level('LOUD')
    finally:
        striker.set_log_level(previous)


@pytest.mark.usefixtures('_close_figures')
def test_get_logger_empty_name():
    assert log.get_logger('').name == 'striker'


S = logging.getLogger('striker')


@pytest.fixture
def _restore_level():
    before = S.level
    yield
    S.setLevel(before)


class _Catch(logging.Handler):
    """Collects the messages that reach it."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self):
        return [r.getMessage() for r in self.records]


@contextlib.contextmanager
def _caught(logger=S):
    h = _Catch()
    logger.addHandler(h)
    try:
        yield h
    finally:
        logger.removeHandler(h)


def _quiet_in_thread():
    """Starts a thread inside emission's quiet block; returns (release,
    join)."""
    entered, release = threading.Event(), threading.Event()

    def run():
        with emission_lib._quiet():  # pylint: disable=protected-access
            entered.set()
            release.wait()

    t = threading.Thread(target=run)
    t.start()
    entered.wait()

    def finish():
        release.set()
        t.join()

    return finish


@pytest.mark.usefixtures('_restore_level')
def test_quiet_and_at_level_interleaved_across_threads_leave_no_trace():
    """Cases A and B: the level ends as it began, whatever the order."""
    log.set_level('INFO')
    finish = _quiet_in_thread()
    cm = log.at_level('DEBUG')
    cm.__enter__()  # pylint: disable=unnecessary-dunder-call
    finish()
    cm.__exit__(None, None, None)
    assert S.level == logging.INFO
    cm = log.at_level('WARNING')
    cm.__enter__()  # pylint: disable=unnecessary-dunder-call
    finish = _quiet_in_thread()
    cm.__exit__(None, None, None)
    finish()
    assert S.level == logging.INFO


@pytest.mark.usefixtures('_restore_level')
def test_set_level_during_another_threads_quiet_sticks():
    """Case C: the user's set_level isn't undone when the quiet ends."""
    log.set_level('INFO')
    finish = _quiet_in_thread()
    log.set_level('WARNING')
    finish()
    assert S.level == logging.WARNING


@pytest.mark.usefixtures('_restore_level')
def test_other_threads_warnings_get_through_a_quiet():
    """Case E (LG-2): quiet hides only its own thread's messages."""
    finish = _quiet_in_thread()
    try:
        with _caught() as h:
            t = threading.Thread(
                target=lambda: log.get_logger('probe').warning('UNRELATED'))
            t.start()
            t.join()
    finally:
        finish()
    assert h.messages() == ['UNRELATED']


@pytest.mark.usefixtures('_restore_level')
def test_quiet_hides_its_own_thread_below_error_but_keeps_budget_tags():
    probe = log.get_logger('probe_quiet')
    with _caught() as h:
        with emission_lib._quiet():  # pylint: disable=protected-access
            probe.warning('hidden')
            probe.warning('budget note', extra={'striker_tag': 'budget'})
            probe.error('shown')
        probe.warning('after')
    assert h.messages() == ['budget note', 'shown', 'after']


@pytest.mark.usefixtures('_restore_level')
def test_asyncio_tasks_interleaving_at_level():
    """Case F: two tasks' at_level blocks, exited out of order."""
    log.set_level('INFO')
    seen = {}

    async def task(level, name, first, second):
        with log.at_level(level):
            first.set()
            await second.wait()
            seen[name] = log._STATE.passes(logging.INFO)  # pylint: disable=protected-access

    async def main():
        e1, e2, go1, go2 = (asyncio.Event() for _ in range(4))
        t1 = asyncio.create_task(task('ERROR', 'error', e1, go1))
        await e1.wait()
        t2 = asyncio.create_task(task('DEBUG', 'debug', e2, go2))
        await e2.wait()
        go1.set()
        await t1
        go2.set()
        await t2

    asyncio.run(main())
    assert S.level == logging.INFO
    # Each task saw its own level, not the other's.
    assert seen == {'error': False, 'debug': True}


@pytest.mark.usefixtures('_restore_level')
def test_lowered_level_doesnt_leak_to_other_threads():
    """While one thread is in at_level('DEBUG'), another stays at INFO."""
    log.set_level('INFO')
    probe = log.get_logger('probe_lower')
    inside, done = threading.Event(), threading.Event()

    def run():
        with log.at_level('DEBUG'):
            inside.set()
            done.wait()

    t = threading.Thread(target=run)
    t.start()
    inside.wait()
    try:
        with _caught() as h:
            probe.debug('other thread debug')
            probe.info('other thread info')
    finally:
        done.set()
        t.join()
    assert h.messages() == ['other thread info']


@pytest.mark.usefixtures('_restore_level')
def test_emission_shows_its_own_budget_warnings():
    """LG-3: the internal model's budget warnings aren't quieted."""
    lam = np.logspace(np.log10(1e-6), np.log10(5e-6), 20)
    opac = ae.opacity_table(8.7e-30, lam)
    atm = ae.atmosphere(8, 16, 24, lambda la, lo, z: 1200.0 + 0 * la, 4e6)
    emission_lib.clear_model_cache()
    with _caught() as h:
        spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False,
                         doppler=True, rotation_period_days=0.05,
                         max_memory_gb=0.106)
    emission_lib.clear_model_cache()
    text = ' | '.join(h.messages())
    assert 'max_memory_gb' in text, text


@pytest.mark.usefixtures('_restore_level')
def test_verbose_false_logs_no_info():
    """LG-4: no INFO line per call with verbose=False (Doppler trim)."""
    lam = np.logspace(np.log10(1e-6), np.log10(5e-6), 40)
    opac = ae.opacity_table(8.7e-30, lam)
    atm = ae.atmosphere(8, 16, 20, lambda la, lo, z: 1200.0 + 0 * la, 4e6)
    with log.at_level('INFO'), _caught() as h:
        spectra.transmission(atm, opac, ae.R_STAR, doppler=True,
                             rotation_period_days=1.0, verbose=False)
    assert not [r for r in h.records if r.levelno < logging.WARNING]


@pytest.mark.usefixtures('_restore_level')
def test_once_keys_rewarn_when_worse_and_the_registry_is_capped(monkeypatch):
    """LG-5: a materially worse case warns again; the registry is an LRU."""
    probe = log.get_logger('probe_once')
    with _caught(probe) as h:
        for n in (3, 5, 9, 40, 41, 900):
            log.warn_once(probe, 'thick at %d', n,
                          key=('thick', log.magnitude(n, 4.0)))
    assert h.messages() == ['thick at 3', 'thick at 5', 'thick at 40',
                            'thick at 900']
    monkeypatch.setattr(log, 'ONCE_CAPACITY', 10)
    for i in range(100):
        log.warn_once(probe, 'n = %d', i)
    assert len(log._STATE.once) <= 10  # pylint: disable=protected-access


@pytest.mark.usefixtures('_restore_level')
def test_root_level_is_respected_until_set_level(monkeypatch):
    """LG-6: basicConfig(level=WARNING) hides striker's INFO lines."""
    root = logging.getLogger()
    probe = log.get_logger('probe_root')
    monkeypatch.setattr(root, 'level', logging.WARNING)
    S.setLevel(log.AUTO_INFO)
    with _caught(root) as h:
        probe.info('hidden by the root level')
        probe.warning('shown')
        log.set_level('INFO')  # The user asks for INFO explicitly.
        probe.info('shown too')
    assert h.messages() == ['shown', 'shown too']


@pytest.mark.usefixtures('_restore_level')
def test_warn_once_names_its_caller_and_keeps_args():
    """LG-7: funcName / pathname are the caller's; msg and args kept."""
    probe = log.get_logger('probe_caller')

    def caller():
        log.warn_once(probe, 'x = %d', 7)

    with _caught(probe) as h:
        caller()
    (rec,) = h.records
    assert rec.funcName == 'caller'
    assert rec.pathname.endswith('test_log.py')
    assert (rec.msg, rec.args) == ('x = %d', (7,))


@pytest.mark.usefixtures('_restore_level')
def test_bad_format_args_dont_raise():
    """LG-11: a placeholder mismatch, or a dict argument, doesn't raise."""
    probe = log.get_logger('probe_fmt')
    probe.propagate = False  # (pytest's own handler fails a bad record)
    try:
        with _caught(probe) as h, contextlib.redirect_stderr(io.StringIO()):
            log.warn_once(probe, 'two %s %s', 1)
            log.warn_once(probe, 'named %(a)s', {'a': 1})
    finally:
        probe.propagate = True
    assert len(h.records) == 2
    assert h.records[-1].getMessage() == 'named 1'


@pytest.mark.usefixtures('_restore_level')
def test_default_handler_uses_the_current_stderr_and_yields():
    """LG-8 / LG-9: stderr looked up at emit time; quiet beside a user
    handler; loud when 'striker' doesn't propagate."""
    (handler,) = [h for h in S.handlers if getattr(h, '_striker_default',
                                                   False)]
    rec = logging.LogRecord('striker.x', logging.WARNING, '', 0, 'hi', None,
                            None)
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        handler.emit(rec)
    assert buf.getvalue() == '[striker] warning: hi\n'
    # Under pytest the root logger has handlers: quiet while propagating...
    assert not handler.filter(rec)
    S.propagate = False
    try:
        # ...but not when 'striker' doesn't propagate to them,
        assert handler.filter(rec)
        with _caught():
            # nor beside the user's own handler on 'striker'.
            assert not handler.filter(rec)
    finally:
        S.propagate = True


def test_stdlib_set_level_during_another_threads_at_level_is_kept():
    logger = logging.getLogger('striker')
    before = log.level()
    inside, release = threading.Event(), threading.Event()

    def worker():
        with log.at_level('DEBUG'):
            inside.set()
            release.wait(5)

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert inside.wait(5)
        logger.setLevel(logging.ERROR)
        release.set()
        t.join(5)
        assert logger.level == logging.ERROR
        assert log.level() == logging.ERROR
    finally:
        release.set()
        t.join(5)
        log.set_level(before)
