"""Honor source yaw only at the pinned native character creation call.

The adapter wraps the original spawn callback. It changes neither source data,
asset selection, locations, warmup, animation setup nor motion transforms.
The pinned native API takes degrees; source ``spawn_positions.rot`` is radians.
"""
import copy
import hashlib
import inspect
import math
from pathlib import Path
import threading


NATIVE_CREATION_API = 'CharacterUtil.load_character_usd_to_stage'
PINNED_NATIVE_CREATION_SOURCE_SHA256 = 'b5cb61f5f681ceeb2263de26e30baa0b19daa5c5675cb32ce96e05e317fdc0c7'
_NATIVE_ATTRIBUTE = 'load_character_usd_to_stage'
_ACTIVE_NATIVE_OWNERS = set()
_ACTIVE_LOCK = threading.Lock()


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(label+' must be a finite number')
    return float(value)


def _position(value, label):
    try:
        if len(value) != 3:
            raise ValueError(label+' must be xyz coordinates')
        values = [value[index] for index in range(3)]
    except (TypeError, IndexError, KeyError) as error:
        raise ValueError(label+' must be xyz coordinates') from error
    return [_number(coordinate,label) for coordinate in values]


class AuthoredSpawnAdapter:
    """Callable with the original ``spawn_character(app, idx, usd, xyz)`` API.

    By default, hash the running loader's actual source file. An explicit
    verified source SHA can also be supplied for isolated callback contracts.
    A different API must be reviewed before use. The descriptor is restored after every
    call, including creation/callback failure; nested use on that owner fails.
    Diagnostic success proves the native creation request, not an actual AG
    pose or an unmoving initial observation. Those require independent records.
    """
    def __init__(self, episode, native_spawn_character, native_character_util,
                 *, source_sha256, native_api_source_sha256=None,
                 source_heading_convention='legacy_native_z_yaw'):
        if source_heading_convention not in ('legacy_native_z_yaw','world_forward_xy'):
            raise ValueError('Unknown authored source heading convention')
        yaw_offset = math.pi/2 if source_heading_convention=='world_forward_xy' else 0.
        loader = getattr(native_character_util,_NATIVE_ATTRIBUTE,None)
        if not callable(loader):
            raise ValueError('Pinned native character creation callback is required')
        actual_source_path = None
        source_identity_mode = 'caller_supplied_verified_sha256'
        if native_api_source_sha256 is None:
            try:
                actual_source_path = inspect.getsourcefile(loader)
                if not actual_source_path:
                    raise ValueError('Native creation callback has no inspectable source file')
                native_api_source_sha256 = hashlib.sha256(Path(actual_source_path).read_bytes()).hexdigest()
                source_identity_mode = 'actual_source_file_sha256'
            except (OSError, TypeError) as error:
                raise ValueError('Cannot verify the actual native creation API source file') from error
        if native_api_source_sha256 != PINNED_NATIVE_CREATION_SOURCE_SHA256:
            raise ValueError('Native creation API source is not the verified pinned degree API')
        if (not isinstance(source_sha256,str) or len(source_sha256)!=64
                or any(character not in '0123456789abcdef' for character in source_sha256)):
            raise ValueError('Original source SHA256 is required')
        if not callable(native_spawn_character):
            raise ValueError('Original native spawn callback is required')
        positions = episode.get('characters',{}).get('spawn_positions')
        if not isinstance(positions,dict) or not positions:
            raise ValueError('Original authored character spawn positions are required')
        characters = {}
        for index,(name,spawn) in enumerate(positions.items()):
            if not isinstance(name,str) or not name or not isinstance(spawn,dict):
                raise ValueError('Invalid authored character spawn entry')
            position = _position(spawn.get('pos'),'Authored spawn position')
            yaw = _number(spawn.get('rot'),'Authored spawn yaw radians')
            native_yaw = yaw + yaw_offset
            heading = math.degrees(native_yaw)
            if not math.isfinite(heading):
                raise ValueError('Authored yaw cannot be converted to native degrees')
            characters[name] = dict(source_index=index,source_position_world=position,
                source_yaw_rad=yaw,native_heading_degrees=heading,
                created_prim_path=None,creation_status='pending',native_creation_calls=0,
                native_api_calls=0,native_stage_name=None,native_location_world=None,asset_path=None)
            body_yaw = yaw if source_heading_convention=='world_forward_xy' else yaw-math.pi/2
            characters[name].update(source_heading_convention=source_heading_convention,
                native_z_yaw_rad=native_yaw,native_z_yaw_offset_rad=yaw_offset,
                native_model_forward_axis=[0.,-1.,0.],
                expected_body_forward_world_yaw_rad=body_yaw,
                expected_body_forward_world_xy=[math.cos(body_yaw),math.sin(body_yaw)])
            if source_heading_convention=='world_forward_xy':
                characters[name]['source_world_forward_yaw_rad']=yaw
        self.native_spawn_character = native_spawn_character
        self.native_character_util = native_character_util
        self._names = tuple(characters)
        self._diagnostic = dict(version=2,source_sha256=source_sha256,scope='initial_creation_only',
            native_api=NATIVE_CREATION_API,native_heading_units='degrees',
            native_api_source_sha256=native_api_source_sha256,
            native_api_source_path=actual_source_path,native_api_source_identity_mode=source_identity_mode,
            unit_basis='pinned_Gf_Rotation_Z_argument_and_actual_CPU_90_degree_binding',
            source_heading_units='radians',characters=characters,
            motion_transform_writes_by_adapter=False,
            boundary='Native creation requests only; actual pre-motion AG pose and clock require independent evidence')
        self._diagnostic.update(source_heading_convention=source_heading_convention,
            native_model_forward_axis=[0.,-1.,0.],native_z_yaw_offset_rad=yaw_offset,
            mapping_basis=('source_world_heading_plus_pi_over_2_for_native_minus_Y_forward'
                           if source_heading_convention=='world_forward_xy'
                           else 'legacy_source_rot_is_native_Z_yaw'),
            public_axis_source='https://docs.isaacsim.omniverse.nvidia.com/5.1.0/action_and_event_data_generation/ext_replicator-agent/customization.html')

    def diagnostic(self):
        return copy.deepcopy(self._diagnostic)

    def assert_complete(self):
        if any(record['creation_status']!='created' or record['native_creation_calls']!=1
               or record['native_api_calls']!=1 for record in self._diagnostic['characters'].values()):
            raise RuntimeError('Not every authored character completed exactly one native creation')
        return self.diagnostic()

    def __call__(self, app, idx, usd_path, spawn_xyz):
        if isinstance(idx,bool) or not isinstance(idx,int) or not 0<=idx<len(self._names):
            raise ValueError('Native spawn index does not match an authored character')
        name = self._names[idx]
        record = self._diagnostic['characters'][name]
        if record['creation_status']!='pending':
            raise RuntimeError('Authored character creation cannot be repeated: '+name)
        position = _position(spawn_xyz,'Native spawn position')
        if math.dist(position,record['source_position_world'])>1e-6:
            raise ValueError('Native spawn callback changed the authored position: '+name)
        owner = self.native_character_util
        key = (id(owner),_NATIVE_ATTRIBUTE)
        original_local = vars(owner).get(_NATIVE_ATTRIBUTE)
        had_local = _NATIVE_ATTRIBUTE in vars(owner)
        original_descriptor = inspect.getattr_static(owner,_NATIVE_ATTRIBUTE)
        original_loader = getattr(owner,_NATIVE_ATTRIBUTE)
        with _ACTIVE_LOCK:
            if key in _ACTIVE_NATIVE_OWNERS:
                raise RuntimeError('Nested or concurrent authored native creation on the same API owner')
            _ACTIVE_NATIVE_OWNERS.add(key)
        patched = False
        record['creation_status'] = 'creating'
        record['asset_path'] = str(usd_path)

        def create(character_usd_path, spawn_location, spawn_rotation, character_stage_name):
            record['native_creation_calls'] += 1
            if record['native_creation_calls']!=1:
                raise RuntimeError('Original spawn callback requested multiple native creations')
            if character_usd_path != usd_path:
                raise ValueError('Original native creation changed the selected asset')
            native_position = _position(spawn_location,'Native creation location')
            # The pinned native callback intentionally converts source doubles
            # to carb.Float3. Compare that exact representation, not an arbitrary
            # larger tolerance or a NavMesh-adjusted position.
            import struct
            native_expected=[struct.unpack('f',struct.pack('f',v))[0]
                             for v in record['source_position_world']]
            if math.dist(native_position,native_expected)>1e-6:
                raise ValueError('Original native creation changed the authored Float3 position')
            record.update(native_expected_float32_world=native_expected,
                          native_float32_quantization_m=math.dist(native_expected,record['source_position_world']))
            if _number(spawn_rotation,'Original native creation heading') != 0.:
                raise ValueError('Original pinned spawn no longer supplies its known zero heading')
            if not isinstance(character_stage_name,str) or not character_stage_name:
                raise ValueError('Original native creation stage name is missing')
            record.update(native_stage_name=character_stage_name,native_location_world=native_position)
            record['native_api_calls'] += 1
            # Preserve the original asset and native location objects and the
            # native stage name. Only the ignored source heading is restored.
            return original_loader(character_usd_path,spawn_location,
                                   record['native_heading_degrees'],character_stage_name)

        try:
            replacement = staticmethod(create) if isinstance(owner,type) else create
            setattr(owner,_NATIVE_ATTRIBUTE,replacement)
            patched = True
            result = self.native_spawn_character(app,idx,usd_path,spawn_xyz)
            if record['native_creation_calls']!=1 or record['native_api_calls']!=1:
                raise RuntimeError('Original spawn callback did not execute one native creation')
            if not isinstance(result,str) or not result.startswith('/'):
                raise ValueError('Original native spawn did not return a created absolute prim path')
            record.update(created_prim_path=result,creation_status='created')
            return result
        except Exception as error:
            record.update(creation_status='failed',error_type=type(error).__name__,error=str(error))
            raise
        finally:
            try:
                if patched:
                    if had_local:
                        setattr(owner,_NATIVE_ATTRIBUTE,original_local)
                    else:
                        delattr(owner,_NATIVE_ATTRIBUTE)
                    if inspect.getattr_static(owner,_NATIVE_ATTRIBUTE) is not original_descriptor:
                        raise RuntimeError('Original native creation descriptor restoration failed')
            finally:
                with _ACTIVE_LOCK:
                    _ACTIVE_NATIVE_OWNERS.discard(key)
