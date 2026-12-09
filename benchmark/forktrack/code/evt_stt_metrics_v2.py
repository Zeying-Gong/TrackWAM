"""EVT STT observation metrics for the independent Isaac model-evaluation v2.

The vision and distance inequalities match the released TrackVLA EVT code.
The positions supplied by the caller remain the two simulators' own roots.
"""
import math


def observation(visible_pixels, width, height, robot_root, target_root):
    if not isinstance(visible_pixels, int) or not isinstance(width, int) or not isinstance(height, int):
        raise ValueError('Pixel count and dimensions must be integers')
    if width <= 0 or height <= 0 or not 0 <= visible_pixels <= width * height:
        raise ValueError('Invalid image or target area')
    if len(robot_root) != 3 or len(target_root) != 3:
        raise ValueError('Expected two 3D simulator roots')
    r = [float(x) for x in robot_root]
    t = [float(x) for x in target_root]
    if not all(math.isfinite(x) for x in r + t):
        raise ValueError('Nonfinite simulator root')
    distance_3d = math.dist(r, t)
    visual = bool(3000 < visible_pixels < width * height * .3)
    following = bool(visual and distance_3d <= 3.0)
    return dict(distance_3d_m=distance_3d, following=following,
                following_success_window=bool(following and distance_3d >= 1.0),
                visual=dict(following_facing=visual,
                            visible_pixels=visible_pixels,
                            min_pixels_exclusive=3000,
                            max_fraction_exclusive=.3,
                            area_fraction=visible_pixels / (width * height),
                            reason='insufficient_area' if visible_pixels <= 3000 else
                                   'too_large_for_following' if visible_pixels >= width * height * .3 else 'usable'))


def score_termination(terminal_reason, actions, final_following, final_success_window, collision):
    """EVT-like final-frame score; target route completion stands for an early stop.

    The original Habitat early-stop metric also checks is_stop_called. Isaac's
    model action API has no stop action, so target route completion is recorded
    explicitly as the nonidentical early-stop event.
    """
    if terminal_reason not in ('human_robot_collision', 'target_commands_done',
                               'action_limit', 'target_too_far'):
        raise ValueError('Unexpected terminal reason')
    if not isinstance(actions, int) or not 0 <= actions <= 300:
        raise ValueError('Actions must be within evaluation budget')
    if collision or terminal_reason in ('human_robot_collision', 'target_too_far'):
        return False
    if terminal_reason == 'action_limit' or actions == 300:
        return bool(final_following)
    return bool(final_success_window)
