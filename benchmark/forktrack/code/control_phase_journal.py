"""Small append-only crash-localization journal, with no simulator queries."""
import json
import os
import stat
import time

_fd = None
_sequence = 0
_context = dict(observation_frame=None, world_time=None, dt=None, reason=None)


def initialize(path, *, owner_reference=None):
    global _fd
    if _fd is not None:
        raise RuntimeError('Control phase journal is already open')
    _fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
    try:
        if owner_reference is not None:
            # /checks is created by the host account, while Isaac runs as root.
            # Preserve private 0600 mode and give only this new output file to
            # that existing directory owner so host recovery can read it.
            owner = os.stat(owner_reference)
            if not stat.S_ISDIR(owner.st_mode):
                raise ValueError('Journal owner reference must be an existing directory')
            if os.geteuid() == 0:
                os.fchown(_fd, owner.st_uid, owner.st_gid)
            elif owner.st_uid != os.geteuid():
                raise PermissionError('Journal writer cannot assign the host owner')
        emit('journal_open')
    except BaseException:
        os.close(_fd)
        _fd = None
        raise


def context(*, observation_frame, world_time, dt=None, reason=None):
    _context.update(observation_frame=observation_frame, world_time=world_time,
                    dt=dt, reason=reason)


def emit(phase):
    global _sequence
    if _fd is None:
        return
    record = dict(sequence=_sequence, phase=phase, wall_monotonic_s=time.monotonic(), **_context)
    payload = (json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if os.write(_fd, payload) != len(payload):
        raise RuntimeError('Incomplete control phase journal write')
    _sequence += 1


def close():
    global _fd
    if _fd is not None:
        emit('journal_close')
        os.close(_fd)
        _fd = None
