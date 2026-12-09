"""Check observed human roots against XY NavMesh, without moving any actor.

These are actual observation endpoints and sampled straight chords (20 Hz for
evt-review-20hz), not every physics step, a curved-motion reconstruction, or a
skeletal mesh/contact certificate.
"""
import copy
import math
import numbers
from collections.abc import Mapping

import numpy as np

from oracle_navmesh_geometry import StrictOracleNavmeshGeometry


POLICY = 'strict_observed_human_root_xy_segments'
BOUNDARY = ('Actual observation endpoints and sampled linear XY chords; '
            '20Hz only for evt-review-20hz, not every physics step or skeletal mesh contact.')


def _number(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError('Invalid finite ' + label)
    return float(value)


def _step(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError('Invalid observation step')
    return int(value)


def _xyz(value):
    if not isinstance(value, (list, tuple, np.ndarray)) or np.shape(value) != (3,):
        raise ValueError('Observed root must contain three finite coordinates')
    return [_number(x, 'root coordinate') for x in value]


def _names(value):
    if (not isinstance(value, (list, tuple)) or not value
            or any(not isinstance(name, str) or not name for name in value)
            or len(set(value)) != len(value)):
        raise ValueError('Complete, unique expected human identities are required')
    return sorted(value)


def _geometry_configuration(radius):
    radius = _number(radius, 'human radius')
    if not .25 <= radius <= .5:
        raise ValueError('Human radius must be within the runtime .25.. .5m range')
    return dict(query_mode='strict_direct_query_closest_point', agent_radius_m=radius,
                max_navmesh_snap_m=.25, endpoint_snap_m=.05,
                sample_spacing_m=max(.08, min(.25, radius * .5)),
                interior_snap_limit_m=max(.04, min(.25 * .35, radius * .5)),
                interior_sample_dtype='float32')


def _configuration(names, radius):
    return dict(version=1, enabled=True, policy=POLICY, expected_actor_names=list(names),
                geometry=_geometry_configuration(radius), boundary=BOUNDARY)


class ObservedHumanMotionGuard:
    def __init__(self, navmesh, point_factory, expected_actor_names, *, agent_radius_m):
        self._names = _names(expected_actor_names)
        self._configuration = _configuration(self._names, agent_radius_m)
        self._geometry = StrictOracleNavmeshGeometry(navmesh, point_factory,
            agent_radius=self._configuration['geometry']['agent_radius_m'],
            max_navmesh_snap=.25, endpoint_snap_m=.05)
        self._previous = None
        self._failure = None

    def configuration(self):
        return copy.deepcopy(self._configuration)

    @property
    def previous_observation(self):
        return copy.deepcopy(self._previous)

    def observe(self, step, timestamp, pedestrian_positions):
        previous = self._previous
        evidence = dict(version=1, policy=POLICY, status='failed', reason=None,
            step=None, timestamp=None,
            previous_step=previous['step'] if previous else None,
            previous_timestamp=previous['timestamp'] if previous else None,
            expected_actor_names=list(self._names), geometry=self.configuration()['geometry'],
            actors={}, calls=dict(path=0, query=0), error=None, boundary=BOUNDARY)
        try:
            evidence['step'] = _step(step)
            evidence['timestamp'] = _number(timestamp, 'observation timestamp')
            if self._failure is not None:
                evidence.update(reason='previous_observed_motion_failed', first_failure=copy.deepcopy(self._failure))
                return evidence
            if (evidence['step'] != (previous['step'] + 1 if previous else 0)
                    or (previous is None and abs(evidence['timestamp']) > 1e-6)
                    or (previous is not None and evidence['timestamp'] <= previous['timestamp'])):
                raise ValueError('Observations must start at step/time zero and advance consecutively in time')
            if not isinstance(pedestrian_positions, Mapping) or set(pedestrian_positions) != set(self._names):
                raise ValueError('Observed human identities are missing or unexpected')
            positions = {name: _xyz(pedestrian_positions[name]) for name in self._names}
            for name in self._names:
                start = previous['positions'][name] if previous else positions[name]
                end = positions[name]
                actor = dict(start_position_world=list(start), end_position_world=list(end),
                    status='failed', path_valid=None, path_diagnostic=None,
                    calls=dict(path=1, query=0), error=None)
                evidence['actors'][name] = actor
                try:
                    valid = self._geometry.path_is_valid(start, end)
                    if type(valid) is not bool:
                        raise ValueError('Observed native geometry returned an unknown result')
                    actor.update(path_valid=valid, status='passed' if valid else 'failed')
                except Exception as error:
                    actor['error'] = type(error).__name__ + ': ' + str(error)
                actor['path_diagnostic'] = self._geometry.last_path_diagnostic
                trace = actor['path_diagnostic']
                actor['calls']['query'] = sum(q['native_query_calls'] for q in trace['queries']) if trace else 0
                for key in evidence['calls']:
                    evidence['calls'][key] += actor['calls'][key]
            if all(actor['status'] == 'passed' for actor in evidence['actors'].values()):
                evidence.update(status='passed', reason='all_observed_segments_valid')
                # Commit only after every actor has genuine complete evidence.
                self._previous = dict(step=evidence['step'], timestamp=evidence['timestamp'],
                                      positions=copy.deepcopy(positions))
                return evidence
            evidence['reason'] = ('native_geometry_unknown' if any(a['path_valid'] is None
                for a in evidence['actors'].values()) else 'observed_segment_invalid')
        except Exception as error:
            evidence.update(reason='invalid_observation_or_evidence', error=type(error).__name__ + ': ' + str(error))
        if self._failure is None:
            self._failure = dict(step=evidence['step'], timestamp=evidence['timestamp'], reason=evidence['reason'])
        return evidence


def audit_observed_human_motion(rows, manifest, audit_strict_path_record):
    """Bind complete passing records to real retained rows and pinned settings.

The supplied callback is the existing strict path-record auditor, avoiding an
import cycle with tracking_review_audit. A failed runtime record never passes.
"""
    config = manifest.get('observed_human_motion')
    if config is None:
        return None
    paths = manifest.get('character_paths')
    if (manifest.get('human_static_path_guard') is not True or not isinstance(paths, dict)
            or any(not isinstance(path, str) or not path.startswith('/') for path in paths.values())
            or len(set(paths.values())) != len(paths)):
        raise ValueError('Observed human motion requires the complete native guarded actor manifest')
    names = _names(list(paths))
    expected_config = _configuration(names, manifest.get('human_nav_radius_m'))
    if (not isinstance(config, dict) or config != expected_config
            or type(config.get('version')) is not int or config.get('enabled') is not True):
        raise ValueError('Observed human motion configuration differs from the runtime human radius/policy')
    if not callable(audit_strict_path_record) or not isinstance(rows, list) or not rows:
        raise ValueError('Observed human motion requires retained observations and the strict path auditor')
    previous = None
    path_calls = query_calls = 0
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or _step(row.get('step')) != index:
            raise ValueError('Observed human rows must have consecutive steps starting at zero')
        timestamp = _number(row.get('timestamp'), 'row timestamp')
        if ((previous is None and abs(timestamp) > 1e-6)
                or (previous is not None and timestamp <= previous['timestamp'])):
            raise ValueError('Observed human row timestamps did not advance from zero')
        actual = row.get('pedestrian_positions')
        if not isinstance(actual, Mapping) or set(actual) != set(names):
            raise ValueError('Actual retained human identities differ from manifest')
        positions = {name: _xyz(actual[name]) for name in names}
        record = row.get('actual_motion_geometry')
        if (not isinstance(record, dict) or type(record.get('version')) is not int or record['version'] != 1
                or record.get('policy') != POLICY or record.get('boundary') != BOUNDARY
                or record.get('status') != 'passed' or record.get('reason') != 'all_observed_segments_valid'
                or record.get('error') is not None or record.get('expected_actor_names') != names
                or record.get('geometry') != expected_config['geometry']
                or _step(record.get('step')) != index
                or _number(record.get('timestamp'), 'motion timestamp') != timestamp):
            raise ValueError('Missing, failed, stale or unbound observed human motion record')
        if previous is None:
            if record.get('previous_step') is not None or record.get('previous_timestamp') is not None:
                raise ValueError('First observed segment claimed an earlier observation')
        elif (_step(record.get('previous_step')) != index - 1
                or _number(record.get('previous_timestamp'), 'previous motion timestamp') != previous['timestamp']):
            raise ValueError('Observed segment did not use the immediately previous observation')
        actors = record.get('actors')
        if not isinstance(actors, dict) or set(actors) != set(names):
            raise ValueError('Observed geometry omitted a manifest actor')
        row_queries = 0
        for name in names:
            actor = actors[name]
            start = previous['positions'][name] if previous else positions[name]
            end = positions[name]
            if (not isinstance(actor, dict) or actor.get('status') != 'passed'
                    or actor.get('path_valid') is not True or actor.get('error') is not None
                    or _xyz(actor.get('start_position_world')) != start
                    or _xyz(actor.get('end_position_world')) != end):
                raise ValueError('Observed segment differs from actual consecutive human roots')
            valid, count = audit_strict_path_record(actor.get('path_diagnostic'), start, end,
                expected_config['geometry'], 'observed human ' + name)
            if (valid is not True or type(count) is not int or count < 2
                    or not _calls_equal(actor.get('calls'), 1, count)):
                raise ValueError('Observed segment lacks complete genuine query evidence')
            row_queries += count
        if not _calls_equal(record.get('calls'), len(names), row_queries):
            raise ValueError('Observed human motion callback counts disagree')
        path_calls += len(names)
        query_calls += row_queries
        previous = dict(timestamp=timestamp, positions=positions)
    return dict(passed=True, observations=len(rows), actor_segments=path_calls,
                geometry_callback_counts=dict(path=path_calls, query=query_calls),
                configuration=expected_config, boundary=BOUNDARY)


def _calls_equal(value, paths, queries):
    return (isinstance(value, dict) and value == dict(path=paths, query=queries)
            and all(type(value.get(key)) is int for key in ('path', 'query')))
