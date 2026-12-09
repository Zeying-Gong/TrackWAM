"""EVT trained_agent.py far-loss counter, evaluated after each action observation.

This is deliberately separate from the existing STT oracle/admission runtime.
"""
import math


def update_far_count(previous, following_evt, root_distance_3d):
    if not isinstance(previous, int) or previous < 0:
        raise ValueError('previous far count must be a nonnegative integer')
    if not math.isfinite(root_distance_3d) or root_distance_3d < 0:
        raise ValueError('root distance must be finite and nonnegative')
    count = 0 if following_evt else previous
    if root_distance_3d > 4.0:
        count += 1
    return count, count > 20
