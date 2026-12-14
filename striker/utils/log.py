"""Messages to the user: all of striker's output goes through here.

striker reports through Python's standard logging module, on the logger
named 'striker' (each module logs on a child of it). Warnings always show;
the informational messages show with verbose=True. To see warnings only::

    striker.set_log_level('WARNING')

at_level and quiet change the level inside a with block, for the current
thread or asyncio task only. Errors are raised as exceptions, not logged.

How this works with an application's own logging setup: docs/settings.rst.
"""
import collections
import collections.abc
import contextlib
import contextvars
import logging
import math
import sys
import threading

LOGGER_NAME = 'striker'
# striker's default level: INFO, unless a configured root logger is higher
# (see the module docstring).
AUTO_INFO = logging.INFO - 1
# warn_once remembers at most this many messages (the least recently shown
# are forgotten first), so messages with changing numbers can't grow it
# without bound.
ONCE_CAPACITY = 4096

_logger = logging.getLogger(LOGGER_NAME)


class _State:
    """Logging state shared by striker's loggers; also their filter.

    Kept on the 'striker' logger, so that reloading this module shares one
    state, and the filter attached to the loggers stays this one.

    Attributes:
      quiet: contextvar, None or (level, tags): records below level are
        dropped unless their striker_tag is in tags (quiet()).
      level: contextvar, None or the level at_level set in this context.
      lowered: Counter of the levels of the active at_level blocks below
        the logger's level (the logger is lowered to the lowest of them, so
        that their records are created; the filter drops other contexts'
        records below the base level).
      base: The level set_level set, while some block is lowered.
      applied: The level at_level / set_level last gave the logger while
        some block is lowered (if the logger's level differs, the user set
        it with logging's own setLevel: that becomes the base).
      once: OrderedDict of the messages warn_once has shown (an LRU).
    """

    def __init__(self):
        self.quiet = contextvars.ContextVar('striker_log_quiet', default=None)
        self.level = contextvars.ContextVar('striker_log_level', default=None)
        self.lock = threading.Lock()
        self.lowered = collections.Counter()
        self.base = None
        self.applied = None
        self.once = collections.OrderedDict()

    def passes(self, levelno, tag=None):
        """Returns whether a record of levelno (and tag) is shown here."""
        q = self.quiet.get()
        if q is not None and levelno < q[0] and (tag is None or
                                                 tag not in q[1]):
            return False
        ctx = self.level.get()
        if ctx is not None:
            return levelno >= ctx
        base = self.base if self.lowered else None
        applied = self.applied
        if base is not None and applied is not None and (_logger.level !=
                                                          applied):
            base = _logger.level  # Set by the user with logging's setLevel.
        if base is not None and levelno < base:
            return False
        level = _logger.level if base is None else base
        if level == AUTO_INFO and levelno < logging.WARNING:
            root = logging.getLogger()
            if (root.handlers and _logger.propagate and
                    levelno < root.getEffectiveLevel()):
                return False
        return True

    def filter(self, record):
        """logging.Filter interface (attached to every striker logger)."""
        return self.passes(record.levelno, getattr(record, 'striker_tag',
                                                   None))


def _state():
    """The shared _State (created on first import)."""
    state = getattr(_logger, '_striker_log_state', None)
    if state is None:
        state = _State()
        _logger._striker_log_state = state  # pylint: disable=protected-access
    return state


_STATE = _state()


class _Formatter(logging.Formatter):
    """Formats a record as '[striker] message', each line prefixed.

    WARNING and above also name their level: '[striker] warning: ...'.
    """

    def format(self, record):
        text = super().format(record)
        if record.levelno >= logging.WARNING:
            text = f'{record.levelname.lower()}: {text}'
        return '\n'.join(f'[striker] {line}' for line in text.splitlines())


class _StderrHandler(logging.StreamHandler):
    """A StreamHandler writing to whatever sys.stderr is when it emits.

    (So contextlib.redirect_stderr and pytest's capsys capture it, and a
    stderr closed and replaced later doesn't break it.)
    """

    def __init__(self):
        logging.Handler.__init__(self)  # pylint: disable=non-parent-init-called

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value):
        del value  # Always the current sys.stderr.


def _default_handler_emits(record):
    """Returns whether the default handler should emit record.

    Not when the record also reaches the root logger's handlers (it would
    show twice), nor when the user attached another handler to 'striker'.
    """
    del record  # Unused: the decision does not depend on the record.
    if _logger.propagate and logging.getLogger().handlers:
        return False
    return all(
        getattr(h, '_striker_default', False) for h in _logger.handlers)


def _install_default_handler():
    """Attaches the stderr handler to the 'striker' logger, once.

    Nothing is attached if the logger already has a handler (the user's, or
    this one from an earlier import), and the level is set to AUTO_INFO
    only if the user has not set one.
    """
    if not _logger.handlers:
        handler = _StderrHandler()
        handler.setFormatter(_Formatter('%(message)s'))
        handler.addFilter(_default_handler_emits)
        handler._striker_default = True  # pylint: disable=protected-access
        _logger.addHandler(handler)
    if _logger.level == logging.NOTSET:
        _logger.setLevel(AUTO_INFO)
    _logger.addFilter(_STATE)


def get_logger(name):
    """Returns the logger for a striker module.

    Args:
        name: The module's __name__ (e.g. 'striker.rt.emission'), or a short
            name, which is put under 'striker'.

    Returns:
        A logging.Logger that is 'striker' or a child of it, with striker's
        filter (at_level, quiet) attached.
    """
    if not name:
        name = LOGGER_NAME
    if name != LOGGER_NAME and not name.startswith(LOGGER_NAME + '.'):
        name = f'{LOGGER_NAME}.{name}'
    logger = logging.getLogger(name)
    logger.addFilter(_STATE)  # (addFilter skips a filter already there)
    return logger


def _as_level(level):
    """Returns a logging level as an int.

    Args:
        level: An int from 0 (NOTSET) to 50 (CRITICAL), or a level name such
            as 'INFO' or 'warning'.

    Raises:
        ValueError: If level is not a known level name or such an int.
    """
    if isinstance(level, str):
        # logging.getLevelName maps a known name to its int (Python 3.10
        # has no getLevelNamesMapping).
        value = logging.getLevelName(level.strip().upper())
        if not isinstance(value, int):
            raise ValueError(f'unknown log level {level!r}; use DEBUG, INFO, '
                             'WARNING, ERROR or CRITICAL')
        return value
    if isinstance(level, int) and not isinstance(level, bool):
        if not logging.NOTSET <= level <= logging.CRITICAL:
            raise ValueError('a log level int is from 0 (NOTSET) to 50 '
                             f'(CRITICAL), not {level}')
        return level
    raise ValueError(f'a log level is a name or an int, not {level!r}')


def set_level(level):
    """Sets how much striker reports (globally: every thread and task).

    Args:
        level: 'DEBUG', 'INFO' (warnings plus the messages of verbose=True),
            'WARNING' (warnings only), 'ERROR', 'CRITICAL', or the matching
            logging int.

    Returns:
        The previous level, as an int (AUTO_INFO, 19, for the default).

    Raises:
        ValueError: If level is not a level.
    """
    level = _as_level(level)
    with _STATE.lock:
        if _STATE.lowered:
            _adopt_user_level()
            previous, _STATE.base = _STATE.base, level
            _set_lowered()
        else:
            previous = _logger.level
            _logger.setLevel(level)
    return previous


def level():
    """striker's level as set_level set it (at_level blocks aside)."""
    with _STATE.lock:
        if _STATE.lowered:
            _adopt_user_level()
            return _STATE.base
        return _logger.level


def _adopt_user_level():
    """While blocks are lowered: if the logger's level is no longer the one
    at_level gave it, the user set it (logging's setLevel); make that the
    base. Call with _STATE.lock held."""
    if _STATE.applied is not None and _logger.level != _STATE.applied:
        _STATE.base = _logger.level


def _set_lowered():
    """Gives the logger the lowest active block's level (or the base).
    Call with _STATE.lock held and some block lowered."""
    _STATE.applied = min(min(_STATE.lowered), _STATE.base)
    _logger.setLevel(_STATE.applied)


@contextlib.contextmanager
def at_level(level):  # pylint: disable=redefined-outer-name
    """Sets striker's log level for the code inside a with block.

        with striker.log.at_level('ERROR'):
            spec = striker.spectra.transmission(...)  # no warnings shown

    Only the current thread (or asyncio task) is affected; see the module
    docstring.

    Args:
        level: As for set_level.

    Yields:
        None.
    """
    level = _as_level(level)
    token = _STATE.level.set(level)
    lowered = False
    with _STATE.lock:
        if _STATE.lowered:
            _adopt_user_level()
        if level < _logger.getEffectiveLevel():
            # Records below the logger's level are never created: lower it
            # while the block runs (the filter keeps other contexts at the
            # base level).
            if not _STATE.lowered:
                _STATE.base = _logger.level
            _STATE.lowered[level] += 1
            _set_lowered()
            lowered = True
    try:
        yield
    finally:
        _STATE.level.reset(token)
        if lowered:
            with _STATE.lock:
                # A level the user set meanwhile with logging's own
                # setLevel is kept (it becomes the base).
                _adopt_user_level()
                _STATE.lowered[level] -= 1
                if _STATE.lowered[level] <= 0:
                    del _STATE.lowered[level]
                if _STATE.lowered:
                    _set_lowered()
                else:
                    _logger.setLevel(_STATE.base)
                    _STATE.base = None
                    _STATE.applied = None


@contextlib.contextmanager
def quiet(level='ERROR', keep=()):  # pylint: disable=redefined-outer-name
    """Hides striker's messages below level inside a with block.

    For striker's own internal calls (e.g. emission building a transmission
    model), whose messages would confuse. Like at_level it affects only the
    current thread or asyncio task, and it never changes the logger's
    level, so other threads' messages and the user's set_level are
    untouched.

    Args:
        level: Records below it are hidden (as for set_level).
        keep: Tags of records still shown (a record's striker_tag, set with
            logger.warning(..., extra={'striker_tag': tag}) or warn_once's
            tag=), e.g. ('budget',).

    Yields:
        None.
    """
    token = _STATE.quiet.set((_as_level(level), frozenset(keep)))
    try:
        yield
    finally:
        _STATE.quiet.reset(token)


def _format(msg, args):
    """msg % args as logging would, without raising."""
    if not args:
        return str(msg)
    if (len(args) == 1 and isinstance(args[0], collections.abc.Mapping) and
            args[0]):
        args = args[0]
    try:
        return str(msg) % args
    except (TypeError, ValueError, KeyError):
        return f'{msg} {args!r}'


def warn_once(logger, msg, *args, key=None, tag=None):
    """Logs a warning, unless the same message was already shown.

    For warnings that would otherwise repeat on every spectrum call. The
    record keeps msg and args (formatted by logging, as for
    logger.warning) and names warn_once's caller.

    Args:
        logger: The logger to warn on.
        msg: The message, with %-style placeholders for args.
        *args: The values for the placeholders.
        key: What counts as "the same message" (default: the formatted
            text); give one for a warning whose numbers change from call to
            call but should show only once, including in it what makes a
            later case materially different (e.g. magnitude(...)).
        tag: The record's striker_tag (see quiet).
    """
    state = _STATE
    if not (logger.isEnabledFor(logging.WARNING) and
            state.passes(logging.WARNING, tag)):
        return  # Not shown now, so it may show later.
    seen = (logger.name, _format(msg, args) if key is None else key)
    with state.lock:
        if seen in state.once:
            state.once.move_to_end(seen)
            return
        state.once[seen] = None
        while len(state.once) > ONCE_CAPACITY:
            state.once.popitem(last=False)
    extra = None if tag is None else {'striker_tag': tag}
    # stacklevel=2: the record names warn_once's caller.
    logger.warning(msg, *args, stacklevel=2, extra=extra)


def magnitude(x, base=10.0):
    """An order-of-magnitude bucket of x > 0 (None otherwise).

    For warn_once keys, so that a materially worse case of a
    once-per-session warning shows again.
    """
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x <= 0:
        return None
    return int(math.floor(math.log(x) / math.log(base)))


def reset_once():
    """Forgets the warnings warn_once has shown, so they show again."""
    with _STATE.lock:
        _STATE.once.clear()


_install_default_handler()
