"""Apply explicitly reviewed, source-bound small navigation goal corrections."""
import copy
import hashlib
import json
import math


def repair_human_goals(episode, source_sha256, specification):
    if specification.get('source_sha256') != source_sha256:
        raise ValueError('Human goal correction belongs to another source episode')
    limit = float(specification['maximum_goal_change_m'])
    if not math.isfinite(limit) or not 0 < limit <= .25:
        raise ValueError('Human goal correction must be bounded by 0.25 metres')
    revised = copy.deepcopy(episode)
    edits = []
    seen = set()
    for item in specification['edits']:
        key = (item['character'], item['command_index'])
        if key in seen:
            raise ValueError('Duplicate human goal correction')
        seen.add(key)
        command = revised['characters']['commands'][key[0]][key[1]]
        before = [float(value) for value in command['params'][:3]]
        after = [float(value) for value in item['corrected_xyz']]
        if (command['cmd'] != 'GoTo' or before != item['original_xyz']
                or len(after) != 3 or not all(math.isfinite(v) for v in after)):
            raise ValueError('Human goal correction does not match authored GoTo')
        distance = math.dist(before, after)
        if distance > limit:
            raise ValueError('Human goal correction exceeds reviewed bound')
        command['params'][:3] = [format(value, '.17g') for value in after]
        edits.append(dict(character=key[0], command_index=key[1],
                          original_xyz=before, corrected_xyz=after, change_m=distance))
    return revised, dict(source_sha256=source_sha256, edits=edits,
        maximum_goal_change_m=limit, navmesh_diagnostic_sha256=specification['navmesh_diagnostic_sha256'],
        human_agent_radius_m=specification['human_agent_radius_m'],
        original_spawn_appearance_and_source_routes_preserved=True,
        effective_goal_commands_changed=True,
        specification_sha256=hashlib.sha256(json.dumps(specification,sort_keys=True,separators=(',',':')).encode()).hexdigest())
