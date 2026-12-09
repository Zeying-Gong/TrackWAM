"""Strict read-only AG value decoding; never flattens arbitrary array shapes."""
import math
import numbers
import traceback


def describe(value):
    result = dict(raw_type=type(value).__module__ + '.' + type(value).__qualname__, raw_repr=None, raw_length=None)
    try: result['raw_repr'] = repr(value)
    except Exception as error: result['raw_repr_error'] = repr(error)
    try: result['raw_length'] = len(value)
    except Exception as error: result['raw_length_error'] = repr(error)
    if isinstance(value, (list, tuple)):
        result['element_types'] = [type(v).__module__ + '.' + type(v).__qualname__ for v in value]
        result['element_lengths'] = []
        for element in value:
            try: result['element_lengths'].append(len(element))
            except Exception: result['element_lengths'].append(None)
    return result


class ReadbackDecodeError(ValueError):
    def __init__(self, field, raw, reason):
        self.field, self.raw_description = field, describe(raw)
        super().__init__(field + ': ' + reason + '; raw=' + repr(self.raw_description))


def scalar_or_singleton(raw, field):
    if isinstance(raw, (list, tuple)):
        if len(raw) != 1: raise ReadbackDecodeError(field, raw, 'expected scalar or exactly one element')
        return raw[0], 'singleton_' + type(raw).__name__
    return raw, 'scalar'


def decode_walk(raw):
    value, mode = scalar_or_singleton(raw, 'Walk')
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ReadbackDecodeError('Walk', raw, 'expected finite non-bool numeric value, without nested wrapper')
    return float(value), mode


def decode_action(raw):
    if isinstance(raw, (list, tuple)) and len(raw) == 0:
        return None, 'unavailable_empty_readback'
    value, mode = scalar_or_singleton(raw, 'Action')
    if not isinstance(value, str): raise ReadbackDecodeError('Action', raw, 'expected string, without nested wrapper')
    return value, mode


def vector_array(value):
    if isinstance(value, (str, bytes, dict)) or value is None: raise ValueError('not a vector array')
    result = []
    for i in range(len(value)):
        point = value[i]
        if isinstance(point, (str, bytes, dict)) or len(point) != 3: raise ValueError('point is not exactly xyz')
        xyz = [point[j] for j in range(3)]
        if any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) for v in xyz): raise ValueError('point components are not finite numeric scalars')
        result.append([float(v) for v in xyz])
    return result


def decode_path_points(raw):
    if raw is None: return None, 'uninitialized_none'
    interpretations = []; errors = []
    try: interpretations.append((vector_array(raw), 'direct_vector_array'))
    except Exception as error: errors.append(dict(interpretation='direct_vector_array', error=repr(error), traceback=traceback.format_exc()))
    if isinstance(raw, (list, tuple)) and len(raw) == 1:
        try: interpretations.append((vector_array(raw[0]), 'single_layer_wrapper_vector_array'))
        except Exception as error: errors.append(dict(interpretation='single_layer_wrapper_vector_array', error=repr(error), traceback=traceback.format_exc()))
    if len(interpretations) != 1:
        error = ReadbackDecodeError('PathPoints', raw, 'shape must have one unique vector-array interpretation')
        error.decode_attempts = errors
        raise error
    return interpretations[0]
