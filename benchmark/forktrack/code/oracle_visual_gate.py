"""Visual eligibility for the private oracle; no hidden target coordinates."""
import math

EVT_MIN_AREA_FRACTION = 3000.0 / (384.0 * 384.0)
EVT_MAX_AREA_FRACTION = .3
VISUAL_ORACLE_CONTROL = dict(search_yaw_rps=1.5, image_yaw_gain=4.0,
                             safe_distance_min_m=1.8, safe_distance_max_m=2.4,
                             too_close_distance_m=1.6)


def target_visibility(visible_pixels, width, height):
    if width <= 0 or height <= 0 or not 0 <= visible_pixels <= width * height:
        raise ValueError('Invalid target mask area or image dimensions')
    fraction = float(visible_pixels) / (width * height)
    observable = fraction > EVT_MIN_AREA_FRACTION
    return dict(area_fraction=fraction, observable=observable,
                following_facing=observable and fraction < EVT_MAX_AREA_FRACTION,
                reason='no_pixels' if visible_pixels == 0 else 'insufficient_area' if not observable
                else 'too_large_for_following' if fraction >= EVT_MAX_AREA_FRACTION else 'usable')


def image_yaw_error(center_x, hfov_degrees):
    if not 0 <= center_x <= 1 or not 0 < hfov_degrees < 180:
        raise ValueError('Invalid pixel center or camera FOV')
    return math.atan((.5 - center_x) * 2 * math.tan(math.radians(hfov_degrees / 2)))


class OracleVisualGate:
    def __init__(self, max_age_s=.15, search_yaw_rps=.6, hfov_degrees=67.757):
        self.max_age_s = max_age_s
        self.search_yaw_rps = search_yaw_rps
        self.hfov_degrees = hfov_degrees
        self.search_sign = 1.0

    def decide(self, snapshot, now):
        if not snapshot:
            return dict(allow_navigation=False, reason='missing_observation', observation_frame=None,
                        observation_age_s=None, search_yaw_rps=self.search_sign * self.search_yaw_rps)
        age = float(now) - float(snapshot['world_time'])
        fresh = math.isfinite(age) and -1e-6 <= age <= self.max_age_s
        visual = target_visibility(snapshot['visible_pixels'], snapshot['width'], snapshot['height'])
        center = snapshot.get('center_x')
        center_valid = center is not None and math.isfinite(center) and 0 <= center <= 1
        # Even a small observed fragment can supply search direction. No GT pose.
        if fresh and snapshot['visible_pixels'] > 0 and center_valid and abs(center - .5) > .02:
            self.search_sign = -1.0 if center > .5 else 1.0
        allowed = fresh and visual['observable'] and center_valid
        reason = 'stale_observation' if not fresh else 'invalid_center' if visual['observable'] and not center_valid else visual['reason']
        return dict(allow_navigation=allowed, reason=reason, observation_frame=snapshot['frame'],
                    observation_world_time=snapshot['world_time'],
                    observation_age_s=age, area_fraction=visual['area_fraction'],
                    following_facing=visual['following_facing'],
                    search_yaw_rps=self.search_sign * self.search_yaw_rps,
                    image_yaw_error_rad=image_yaw_error(center, self.hfov_degrees) if fresh and center_valid else None)
