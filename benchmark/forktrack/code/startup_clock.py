"""Observe the fixed frozen startup window; never advances native actors/poses."""
import math


def capture_clock(world, timeline, settings):
    return dict(world_time=float(world.current_time), timeline_seconds=float(timeline.get_current_time()),
                playing=timeline.is_playing(), annotation_frozen=settings.get('/sage_benchmark/annotation_frozen'),
                character_barrier_open=settings.get('/exts/people_sim/character_barrier_open'))


class FrozenStartupClockProbe:
    def __init__(self, world, timeline, settings):
        self.world, self.timeline, self.settings = world, timeline, settings
        self.updates, self.callbacks = [], []

    def on_physics(self, delta):
        self.callbacks.append(dict(callback_delta=float(delta), **capture_clock(self.world, self.timeline, self.settings)))

    def update_once(self, update):
        before = capture_clock(self.world, self.timeline, self.settings)
        first = len(self.callbacks)
        try:
            update()
        finally:
            self.updates.append(dict(index=len(self.updates), before=before,
                                     after=capture_clock(self.world, self.timeline, self.settings),
                                     physics_callbacks=self.callbacks[first:]))

    def diagnostic(self):
        return dict(version=1, phase='frozen_startup_before_pre_motion_and_origin',
                    fixed_update_count=30, updates=self.updates,
                    physics_callback_count=len(self.callbacks),
                    boundary='Original 30 app updates; raw startup/reset ticks retained outside effective actor observations. No pose, timeline-time, or native-update writes.')


def validate_startup_clock(record, physics_dt, rendering_dt):
    rows = record.get('updates')
    if type(record.get('version')) is not int or record['version'] != 1 or type(record.get('fixed_update_count')) is not int or record['fixed_update_count'] != 30 or type(rows) is not list or len(rows) != 30:
        raise ValueError('Startup must retain exactly the original 30 updates')
    total_callbacks = 0
    for index, row in enumerate(rows):
        if type(row.get('index')) is not int or row['index'] != index or type(row.get('physics_callbacks')) is not list:
            raise ValueError('Incomplete startup chronology')
        total_callbacks += len(row['physics_callbacks'])
        for state in [row['before'], row['after'], *row['physics_callbacks']]:
            if state.get('annotation_frozen') is not True or state.get('character_barrier_open') is not False:
                raise ValueError('Actors were not genuinely frozen throughout startup')
            if type(state.get('playing')) is not bool or any(isinstance(state.get(key), bool) or not isinstance(state.get(key), (int, float)) or not math.isfinite(state[key]) for key in ('world_time', 'timeline_seconds')):
                raise ValueError('Unknown startup clock observation')
        if index and row['before'] != rows[index - 1]['after']:
            raise ValueError('Startup update boundaries do not join')
    if type(record.get('physics_callback_count')) is not int or record['physics_callback_count'] != total_callbacks:
        raise ValueError('Startup physics callback count differs')
    for row in rows[-2:]:
        if row['before']['playing'] is not True or row['after']['playing'] is not True:
            raise ValueError('Startup timeline did not settle playing')
        for key in ('world_time', 'timeline_seconds'):
            if abs((row['after'][key] - row['before'][key]) - rendering_dt) > 1e-6:
                raise ValueError('Last two startup updates must really advance both clocks')
        callbacks = row['physics_callbacks']
        if len(callbacks) != 2 or any(isinstance(item.get('callback_delta'), bool) or not isinstance(item.get('callback_delta'), (int, float)) or not math.isfinite(item['callback_delta']) or abs(item['callback_delta'] - physics_dt) > 1e-8 for item in callbacks):
            raise ValueError('Last two startup updates lack two actual physics callbacks')
        if abs(sum(item['callback_delta'] for item in callbacks) - rendering_dt) > 1e-6:
            raise ValueError('Startup physical delta sum differs from actual app advance')
    return dict(status='FROZEN_STARTUP_CLOCK_READY', validated_final_update_indices=[28, 29],
                physics_dt=physics_dt, rendering_dt=rendering_dt, benchmark_accepted=False)
