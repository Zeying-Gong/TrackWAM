"""Experimental wrapper; the original benchmark/native queue stays intact."""
import carb.settings
from character_behavior import BenchmarkCharacterBehavior
import runtime_adapter as root_control
import kinematic_full_events as events


class KinematicBenchmarkCharacterBehavior(BenchmarkCharacterBehavior):
    def on_init(self):
        result = super().on_init()
        root_control.register(self)
        return result

    def on_update(self, current_time, delta_time):
        if carb.settings.get_settings().get('/sage_benchmark/annotation_frozen'):
            return super().on_update(current_time, delta_time)
        events.native_callback(self, current_time, delta_time, 'before_native')
        error = None
        try:
            root_control.before_native(self)
            return super().on_update(current_time, delta_time)
        except Exception as failure:
            error = repr(failure)
            raise
        finally:
            events.native_callback(self, current_time, delta_time, 'after_native', error)

    def subscription_to_command_start(self, current_command):
        events.command_event(self, current_command, 'start')
        return super().subscription_to_command_start(current_command)

    def subscription_to_command_end(self, current_command, status=None):
        events.command_event(self, current_command, 'end', status)
        return super().subscription_to_command_end(current_command, status)
