"""Read-only callback counters for a future zero-dt publication contract.

This draft neither registers callbacks nor advances anything. The caller must
attach ``physics_callback`` once as a read-only World observer and feed the
existing wrapper's before/after native observations to ``native_callback``.
``snapshot`` is only a getter, suitable for exact before/after comparison.
"""
import copy
import math
import numbers


def _dt(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value < 0:
        raise ValueError('actual callback dt must be a nonnegative finite number')
    return float(value)


class CounterObserver:
    def __init__(self, expected_actor_paths):
        if (not isinstance(expected_actor_paths, (list, tuple)) or not expected_actor_paths
                or any(not isinstance(path, str) or not path.startswith('/') for path in expected_actor_paths)
                or len(set(expected_actor_paths)) != len(expected_actor_paths)):
            raise ValueError('complete unique absolute actor paths required')
        self._failure = None
        self._physics = dict(callbacks=0, positive_callbacks=0, zero_callbacks=0, positive_delta_sum=0.)
        self._native = {path:dict(before_callbacks=0, after_callbacks=0,
            positive_callbacks=0, zero_callbacks=0, positive_delta_sum=0.)
            for path in sorted(expected_actor_paths)}
        self._sequence = 0

    def _ready(self):
        if self._failure is not None:
            raise RuntimeError('callback observer failure is sticky: ' + self._failure)

    def _record_failure(self, error):
        if self._failure is None:
            self._failure = type(error).__name__ + ': ' + str(error)

    def physics_callback(self, dt):
        """Observe a genuine physics callback; never call physics or native code."""
        try:
            self._ready()
            dt = _dt(dt)
            self._physics['callbacks'] += 1
            self._physics['positive_callbacks' if dt > 0 else 'zero_callbacks'] += 1
            self._physics['positive_delta_sum'] = math.fsum((self._physics['positive_delta_sum'], dt))
        except Exception as error:
            self._record_failure(error)
            raise

    def native_callback(self, actor_path, dt, phase):
        """Observe the existing before/after wrapper, not a second native call."""
        try:
            self._ready()
            dt = _dt(dt)
            if actor_path not in self._native or phase not in ('before_native', 'after_native'):
                raise ValueError('unexpected actor identity or native callback phase')
            actor = self._native[actor_path]
            before = phase == 'before_native'
            # Match before/after observations one-to-one. Do not silently count
            # a recursive/reentrant callback as an ordinary independent tick.
            if ((before and actor['before_callbacks'] != actor['after_callbacks'])
                    or (not before and actor['before_callbacks'] != actor['after_callbacks'] + 1)):
                raise ValueError('native before/after observations are unbalanced')
            actor['before_callbacks' if before else 'after_callbacks'] += 1
            if before:
                actor['positive_callbacks' if dt > 0 else 'zero_callbacks'] += 1
                actor['positive_delta_sum'] = math.fsum((actor['positive_delta_sum'], dt))
            self._sequence += 1
        except Exception as error:
            self._record_failure(error)
            raise

    def snapshot(self):
        """Return a detached complete counter record, without changing counters."""
        self._ready()
        if self._physics['callbacks'] == 0 or any(
                actor['before_callbacks'] == 0 or actor['before_callbacks'] != actor['after_callbacks']
                for actor in self._native.values()):
            raise ValueError('actual physics and complete native observations not yet available')
        return copy.deepcopy(dict(physics_callback_count=self._physics['callbacks'],
            physics_positive_callbacks=self._physics['positive_callbacks'],
            physics_zero_callbacks=self._physics['zero_callbacks'],
            physics_callback_delta_sum=self._physics['positive_delta_sum'],
            native_callback_sequence_count=self._sequence,
            native_callback_counts=self._native))

    def counts_getter(self):
        """Exact three-key contract consumed by the new publish-probe runtime."""
        observed = self.snapshot()
        return {key:observed[key] for key in ('physics_callback_count',
            'physics_callback_delta_sum', 'native_callback_sequence_count')}
