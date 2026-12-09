"""Frozen initialization readbacks and a conditional public end-time change.

Never writes start/current time, loop, dt, actor state, or native commands.
All observed configuration and partial setter outcomes survive failures.
"""
import json
import math
from pathlib import Path


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def range_readback(timeline):
    observed, errors = {}, []
    for key, method in [('start_seconds', 'get_start_time'), ('end_seconds', 'get_end_time'),
                        ('current_seconds', 'get_current_time'), ('looping', 'is_looping')]:
        try:
            value = getattr(timeline, method)()
            valid = type(value) is bool if key == 'looping' else finite(value)
            observed[key] = value if valid else None
            if not valid: errors.append(dict(field=key, error='Unknown/nonfinite public readback', actual_repr=repr(value)))
        except Exception as error:
            observed[key] = None
            errors.append(dict(field=key, error_type=type(error).__name__, error=str(error)))
    return dict(values=observed, errors=errors)


def queue_initialization_configuration(timeline, settings, output, *, max_seconds, warmup_updates, rendering_dt):
    record = dict(version=2, phase='after_spawn_before_frozen_startup', status='FAILED_INITIALIZATION_CONFIGURATION',
                  expected_walk_speed_fraction=1., actual_walk_speed_fraction=None,
                  before=range_readback(timeline), immediate=None, final=None, set_end_time_attempted=False,
                  requested_end_seconds=None, setter_returned=False, error=None,
                  boundary='Public timeline readbacks; only insufficient end time may be extended. No proof yet of advancing physics or compiled graph behavior.')
    try:
        walk = settings.get('/exts/people_sim/character_walk_speed')
        record['actual_walk_speed_fraction'] = walk if finite(walk) else None
        if not finite(walk): record['walk_readback_invalid_repr'] = repr(walk)
        frozen = settings.get('/sage_benchmark/annotation_frozen'); barrier = settings.get('/exts/people_sim/character_barrier_open')
        record['annotation_frozen'] = frozen if type(frozen) is bool else None
        record['character_barrier_open'] = barrier if type(barrier) is bool else None
        if record['annotation_frozen'] is not True or record['character_barrier_open'] is not False:
            raise ValueError('Initialization configuration is not genuinely frozen with closed barrier')
        if not finite(walk) or abs(walk - 1.) > 1e-8:
            raise ValueError('Actual post-spawn walk speed fraction differs from explicit 1.0')
        if not finite(max_seconds) or max_seconds <= 0 or type(warmup_updates) is not int or warmup_updates != 30 or not finite(rendering_dt) or rendering_dt <= 0:
            raise ValueError('Unknown initialization coverage duration')
        record['required_duration_seconds'] = max_seconds + warmup_updates * rendering_dt + 5.
        if record['before']['errors']: raise ValueError('Unknown initial public timeline range')
        before = record['before']['values']
        required = max(before['start_seconds'], before['current_seconds'], 0.) + record['required_duration_seconds']
        if not finite(required): raise ValueError('Nonfinite required end time')
        record['minimum_required_end_seconds'] = required
        if before['end_seconds'] < required:
            record.update(set_end_time_attempted=True, requested_end_seconds=required,
                          modification_reason='Actual end time does not cover current/start plus diagnostic, original30 warmup and5s margin')
            timeline.set_end_time(required)
            record['setter_returned'] = True
        else:
            record['modification_reason'] = 'Existing actual end time already covers the frozen diagnostic window'
        record['immediate'] = range_readback(timeline)
        if record['immediate']['errors']: raise ValueError('Unknown immediate public timeline range')
        after = record['immediate']['values']
        if any(after[key] != before[key] for key in ('start_seconds', 'current_seconds', 'looping')):
            raise ValueError('Public range configuration changed start/current/loop unexpectedly')
        if record['set_end_time_attempted'] and min(abs(after['end_seconds'] - before['end_seconds']), abs(after['end_seconds'] - required)) > 1e-6:
            raise ValueError('Immediate end is neither original nor queued requested value')
        if not record['set_end_time_attempted'] and after['end_seconds'] != before['end_seconds']:
            raise ValueError('End time changed despite no requested range change')
        record['status'] = 'INITIALIZATION_CONFIGURATION_QUEUED_NOT_MOTION'
        return record
    except Exception as error:
        record['error'] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        if record['immediate'] is None: record['immediate'] = range_readback(timeline)
        Path(output).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def finalize_initialization_configuration(record, timeline, settings, output):
    """Read only after the existing30 frozen updates naturally consume requests."""
    try:
        if record.get('status') != 'INITIALIZATION_CONFIGURATION_QUEUED_NOT_MOTION':
            raise ValueError('Initialization configuration was not successfully queued')
        record['phase'] = 'after_original30_frozen_updates_before_startup_validation'
        record['final'] = range_readback(timeline)
        if record['final']['errors']: raise ValueError('Unknown final public timeline range')
        frozen = settings.get('/sage_benchmark/annotation_frozen'); barrier = settings.get('/exts/people_sim/character_barrier_open')
        record['final_annotation_frozen'] = frozen if type(frozen) is bool else None
        record['final_character_barrier_open'] = barrier if type(barrier) is bool else None
        if frozen is not True or barrier is not False:
            raise ValueError('Range finalization is not genuinely frozen with closed barrier')
        before, final = record['before']['values'], record['final']['values']
        if final['start_seconds'] != before['start_seconds'] or final['looping'] != before['looping']:
            raise ValueError('Startup changed start/loop unexpectedly')
        if final['end_seconds'] + 1e-6 < record['minimum_required_end_seconds']:
            raise ValueError('Final actual end time still does not cover the diagnostic window')
        expected = record['requested_end_seconds'] if record['set_end_time_attempted'] else before['end_seconds']
        if abs(final['end_seconds'] - expected) > 1e-6:
            raise ValueError('Final actual end differs from the sole allowed configuration')
        record['status'] = 'INITIALIZATION_CONFIGURATION_FINAL_READBACK_VERIFIED_NOT_MOTION'
        return record
    except Exception as error:
        record['status'] = 'FAILED_INITIALIZATION_CONFIGURATION_FINALIZE'
        record['error'] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        Path(output).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
