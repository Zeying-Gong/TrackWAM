"""Explicit offline pacing request before World creation; real public readbacks.

Only fixed stepping, PlayEveryFrame and the rendering-rate runloop target are
written. No tick/time/actor writes, manual commit, physics/AG calls or app updates.
Existing30 warmup consumes changes; FPS/ticks stay read-only observations.
"""
import json
import math
from pathlib import Path

FIXED_SETTING = '/app/player/useFixedTimeStepping'


def readback(timeline, settings):
    values, errors = {}, []
    methods = {'play_every_frame': 'get_play_every_frame', 'ticks_per_frame': 'get_ticks_per_frame',
               'ticks_per_second': 'get_ticks_per_second', 'target_framerate': 'get_target_framerate',
               'playing': 'is_playing'}
    for key, method in [('fixed_time_stepping', None), *methods.items(), ('time_codes_per_second', 'get_time_codes_per_second')]:
        try:
            if key == 'fixed_time_stepping': value = settings.get(FIXED_SETTING)
            else:
                if key == 'time_codes_per_second':
                    try: getter = getattr(timeline, method)
                    except AttributeError:
                        method = 'get_time_codes_per_seconds'; getter = getattr(timeline, method)
                    values['time_codes_getter'] = method
                else: getter = getattr(timeline, method)
                value = getter()
            valid = type(value) is bool if key in ('fixed_time_stepping', 'play_every_frame', 'playing') else type(value) is int and value > 0 if key == 'ticks_per_frame' else not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
            values[key] = value if valid else None
            if not valid: errors.append(dict(field=key, method=method, actual_repr=repr(value), error='Unknown/nonfinite/invalid public clock readback'))
        except Exception as error:
            values[key] = None
            errors.append(dict(field=key, method=method, error_type=type(error).__name__, error=str(error)))
    return dict(values=values, errors=errors)


def queue_offline_clock(timeline, settings, output):
    record = dict(version=1, phase='before_world_creation_and_first_reset', status='FAILED_OFFLINE_CLOCK_CONFIGURATION',
                  before=readback(timeline, settings), immediate=None, final=None, writes_requested=[], error=None,
                  boundary='Public settings/API observations; values are not proof of effective engine internals. Strict real physics/clock startup validation still required.')
    try:
        if record['before']['errors']: raise ValueError('Unknown public clock configuration before World creation')
        record['writes_requested'].append(dict(api='settings.set', key=FIXED_SETTING, value=True))
        settings.set(FIXED_SETTING, True)
        record['writes_requested'].append(dict(api='timeline.set_play_every_frame', value=True))
        timeline.set_play_every_frame(True)
        record['immediate'] = readback(timeline, settings)
        if record['immediate']['errors']: raise ValueError('Unknown immediate public clock configuration')
        record['status'] = 'OFFLINE_CLOCK_CONFIGURATION_QUEUED_NOT_MOTION'
        return record
    except Exception as error:
        record['error'] = dict(type=type(error).__name__, message=str(error)); raise
    finally:
        if record['immediate'] is None: record['immediate'] = readback(timeline, settings)
        Path(output).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def finalize_offline_clock(record, timeline, settings, output):
    try:
        if record.get('status') != 'OFFLINE_CLOCK_PREWARMUP_QUEUED_NOT_MOTION': raise ValueError('Offline prewarmup configuration was not queued')
        record['phase'] = 'after_original30_frozen_updates_before_startup_validation'
        record['final'] = readback(timeline, settings)
        if record['final']['errors']: raise ValueError('Unknown final public clock configuration')
        values = record['final']['values']
        if values['fixed_time_stepping'] is not True or values['play_every_frame'] is not True:
            raise ValueError('Actual fixed stepping/PlayEveryFrame not both True')
        if abs(values['target_framerate'] - record['expected_target_framerate']) > 1e-6:
            raise ValueError('Actual target frame rate differs from retained rendering rate')
        record['status'] = 'OFFLINE_CLOCK_FINAL_READBACK_VERIFIED_NOT_MOTION'
        return record
    except Exception as error:
        record['status'] = 'FAILED_OFFLINE_CLOCK_CONFIGURATION_FINALIZE'
        record['error'] = dict(type=type(error).__name__, message=str(error)); raise
    finally:
        Path(output).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def queue_pre_warmup_pacing(record, timeline, settings, output, rendering_dt):
    """Reassert public runloop knobs after World/spawn, before existing30 updates."""
    try:
        if record.get('status') != 'OFFLINE_CLOCK_CONFIGURATION_QUEUED_NOT_MOTION': raise ValueError('Offline configuration was not queued')
        record['pre_warmup_before'] = readback(timeline, settings)
        if record['pre_warmup_before']['errors']: raise ValueError('Unknown public clock configuration before warmup')
        if isinstance(rendering_dt, bool) or not isinstance(rendering_dt, (int, float)) or not math.isfinite(rendering_dt) or rendering_dt <= 0:
            raise ValueError('Unknown retained rendering dt')
        record['expected_target_framerate'] = 1. / rendering_dt
        record['pre_warmup_writes_requested'] = [dict(api='timeline.set_play_every_frame', value=True),
                                                dict(api='timeline.set_target_framerate', value=1. / rendering_dt)]
        timeline.set_play_every_frame(True)
        timeline.set_target_framerate(1. / rendering_dt)
        record['pre_warmup_immediate'] = readback(timeline, settings)
        if record['pre_warmup_immediate']['errors']: raise ValueError('Unknown immediate prewarmup clock configuration')
        record['status'] = 'OFFLINE_CLOCK_PREWARMUP_QUEUED_NOT_MOTION'
        return record
    except Exception as error:
        record['status'] = 'FAILED_OFFLINE_CLOCK_PREWARMUP'
        record['error'] = dict(type=type(error).__name__, message=str(error)); raise
    finally:
        if 'pre_warmup_immediate' not in record: record['pre_warmup_immediate'] = readback(timeline, settings)
        Path(output).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
