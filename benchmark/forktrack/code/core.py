"""Simulator-independent contracts. Ground truth stays in the evaluator."""
import hashlib
import math

ALL_PERSON_COLLISION_POLICY = 'all_person_xy_distance_first_observation_terminal'
LEGACY_COLLISION_POLICY = 'target_only_non_target_record_only'
TARGET_ONLY_COLLISION_POLICY = 'target_only_xy_distance_first_observation_terminal_non_target_record_only'


def validate_episode(document, mode):
    ep = document.get('episode', document)
    if mode not in ('stt', 'dt', 'at'):
        raise ValueError('Explicit task must be stt, dt or at')
    chars = ep['characters']
    names = set(chars['spawn_positions'])
    if not names or names != set(chars['commands']):
        raise ValueError('Spawn and command identities must match')
    if chars.get('num_characters') != len(names):
        raise ValueError('Character count mismatch')
    if ep.get('mode') is not None and ep['mode'].lower() != mode:
        raise ValueError('Explicit task conflicts with source mode')
    target = ep.get('tracking', {}).get('target_character')
    if target not in names:
        raise ValueError('Missing/invalid target identity; fallback forbidden')
    if (mode == 'stt' and len(names) != 1) or (mode != 'stt' and len(names) < 2):
        raise ValueError('Task and character count disagree')
    by_character = ep.get('appearance', {}).get('by_character', {})
    if set(by_character) - names:
        raise ValueError('Appearance contains unknown character identities')
    if mode == 'at' and set(by_character) != names:
        raise ValueError('AT requires appearance metadata for every character')
    flagged = {n for n, a in by_character.items()
               if a.get('is_target')}
    if flagged and flagged != {target}:
        raise ValueError('Conflicting appearance target identity')
    if mode == 'at' and not ep.get('appearance', {}).get('by_character', {}).get(target):
        raise ValueError('Appearance task requires target appearance')
    return ep, target


def scene_split(scene, seed='sage-tracking-v1'):
    # Physical USDA identity, not truncated collector run name or episode ID.
    physical = scene.rsplit('_', 1)[-1]
    bucket = int(hashlib.sha256((seed + ':' + physical).encode()).hexdigest(), 16) % 100
    return 'train' if bucket < 70 else 'validation' if bucket < 85 else 'test'


def task_instruction(ep, target, mode):
    if mode != 'at':
        return 'Follow the person in the initial reference image.'
    by_character = ep['appearance']['by_character']
    def signature(entry):
        return tuple(sorted({(v.get('category'), v.get('color_word'))
                             for v in entry.get('parts', {}).values()
                             if v.get('category') and v.get('color_word')}))
    traits = signature(by_character[target])
    if not traits:
        raise ValueError('AT needs explicit garment/color description')
    if any(signature(v) == traits for n,v in by_character.items() if n != target):
        raise ValueError('AT description is ambiguous across characters')
    return 'Follow the person wearing ' + ', '.join(color+' '+category for category,color in traits) + '.'


def observation(rgb, timestamp, task, instruction, reference_rgb=None):
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError('Invalid observation clock')
    return dict(rgb=rgb, timestamp=timestamp, task=task,
                instruction=instruction, reference_rgb=reference_rgb)


def validate_action(action):
    if set(action) != {'velocity', 'target_pixel'}:
        raise ValueError('Policy response requires velocity and target_pixel only')
    v = action['velocity']
    if len(v) != 3 or any(not math.isfinite(float(x)) for x in v):
        raise ValueError('Invalid [forward, lateral, yaw] velocity')
    if any(abs(float(x)) > lim for x, lim in zip(v, (1.0, 0.5, 1.5))):
        raise ValueError('Action exceeds benchmark limits')
    p = action['target_pixel']
    if p is not None and (len(p) != 2 or any(not math.isfinite(float(x)) for x in p)):
        raise ValueError('Invalid predicted target pixel')
    return [float(x) for x in v], p


def distance_collision_roles(positions, robot_position, target, threshold=.5):
    """Record all close pedestrians, but fail only when the target is close."""
    if target not in positions or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError('Valid target identity and positive collision threshold required')
    distances = {name:math.hypot(float(point[0])-float(robot_position[0]),
                               float(point[1])-float(robot_position[1]))
                 for name,point in positions.items()}
    if any(not math.isfinite(value) for value in distances.values()):
        raise ValueError('Nonfinite collision distance')
    hits = sorted(name for name,value in distances.items() if value < threshold)
    return dict(distance_collision_characters=hits,
                target_robot_collision=target in hits,
                non_target_robot_collision_characters=[name for name in hits if name != target],
                collision_counts_as_robot_failure=target in hits,
                collision_failure_characters=[target] if target in hits else [],
                collision_distances_m={name: distances[name] for name in sorted(distances)},
                robot_collision_failure_policy=TARGET_ONLY_COLLISION_POLICY)


def first_collision_event(roles, step, timestamp, threshold=.5):
    if not roles['collision_counts_as_robot_failure']:
        return None
    return dict(step=step, timestamp=timestamp, threshold_m=threshold,
                metric='human_robot_root_xy_euclidean_strict_less_than',
                characters=list(roles['collision_failure_characters']),
                distances_m={name: roles['collision_distances_m'][name]
                             for name in roles['collision_failure_characters']})


def rollout_termination(step, timestamp, target_done, until_target_done, max_actions, roles):
    """A decision before action dispatch. Collision wins simultaneous endings."""
    collision = first_collision_event(roles, step, timestamp)
    reason = ('human_robot_collision' if collision is not None else
              'target_commands_done' if until_target_done and target_done else
              'action_limit' if step == max_actions else None)
    if reason is None:
        return None
    return dict(schema_version=2, reason=reason, complete=bool(target_done),
                target_complete=bool(target_done), task_success=False if collision is not None else None,
                task_evaluation_status=('collision_failure' if collision is not None else
                    'pending_protocol_for_non_collision' if reason=='target_commands_done' else 'not_evaluated_action_limit'),
                valid_task_outcome=reason in ('human_robot_collision', 'target_commands_done'),
                timestamp=timestamp, actions=step,
                robot_collision_failure_policy=TARGET_ONLY_COLLISION_POLICY,
                first_collision_event=collision)


def summarize(rows):
    if not rows:
        raise ValueError('Empty rollout')
    times = [r['timestamp'] for r in rows]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Non-monotonic simulator clock')
    losses = []
    start = None
    recovered = 0
    switches = 0
    previous_identity = None
    for r in rows:
        if not r['visible_pixels'] and start is None:
            start = r['timestamp']
        elif r['visible_pixels'] and start is not None:
            losses.append(r['timestamp']-start)
            recovered += 1
            start = None
        identity = r.get('predicted_character')
        if identity is not None:
            switches += int(previous_identity is not None and previous_identity != identity)
            previous_identity = identity
    if start is not None:
        losses.append(times[-1]-start)
    result = dict(frames=len(rows), duration=times[-1]-times[0],
                following_rate=sum(r['following'] for r in rows)/len(rows),
                visible_rate=sum(r['visible_pixels'] > 0 for r in rows)/len(rows),
                identity_correct_rate=sum(r['identity_correct'] is True for r in rows)/len(rows),
                identity_prediction_coverage=sum(r['identity_correct'] is not None for r in rows)/len(rows),
                navmesh_blocked_steps=sum(r['navmesh_blocked'] for r in rows),
                pedestrian_proximity_steps=sum(r['pedestrian_proximity'] for r in rows),
                identity_switches=switches, recovered_visibility_events=recovered,
                visibility_loss_durations_s=losses,
                physical_contact_rate=None,
                physical_contact_status='unsupported_camera_carrier')
    if all('collision_counts_as_robot_failure' in row for row in rows):
        policies = {row.get('robot_collision_failure_policy', LEGACY_COLLISION_POLICY) for row in rows}
        if len(policies) != 1 or not policies <= {ALL_PERSON_COLLISION_POLICY, TARGET_ONLY_COLLISION_POLICY, LEGACY_COLLISION_POLICY}:
            raise ValueError('Mixed or unknown collision protocol')
        policy = next(iter(policies))
        result.update(robot_collision_failure_policy=policy,
                      target_robot_collision_steps=sum(row['target_robot_collision'] for row in rows),
                      non_target_robot_collision_steps=sum(bool(row['non_target_robot_collision_characters']) for row in rows),
                      collision_failure_observed=any(row['collision_counts_as_robot_failure'] for row in rows))
        if policy in (ALL_PERSON_COLLISION_POLICY, TARGET_ONLY_COLLISION_POLICY):
            first = next((row for row in rows if row['collision_counts_as_robot_failure']), None)
            result.update(first_collision_event=None if first is None else
                          first_collision_event(first, first['step'], first['timestamp']),
                          target_complete=bool(rows[-1]['target_commands_done']),
                          termination_reason=rows[-1]['terminal_reason'],
                          task_success=False if first is not None else None,
                          task_evaluation_status=('collision_failure' if first is not None else
                              'pending_protocol_for_non_collision' if rows[-1]['terminal_reason']=='target_commands_done' else 'not_evaluated_action_limit'))
    return result
