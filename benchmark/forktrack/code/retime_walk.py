"""Retime only the MotionMatching walk database in a new, private USD copy.

Walk is an idle/walk blend weight, not a metres-per-second setting. This helper
changes source animation time samples together, including both root motion and
skeletal motion. It leaves Idle commands, Idle clips and the simulation clock
alone. The caller must measure the resulting walking speed in a real rollout.
"""
import hashlib
import json
import math
from pathlib import Path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def retime_walk_clips(stage, output_dir, multiplier):
    """Return provenance after replacing Walk payloads in the session layer.

    Generated files belong to output_dir/private/retimed_walk. Original assets
    are read only. MotionMatching.inputs:clips is a relationship to animation
    prims, so the prim paths are retained and their payloads point to the copies.
    """
    from pxr import Sdf, Usd

    multiplier = float(multiplier)
    if not math.isfinite(multiplier) or not 1 <= multiplier <= 10:
        raise ValueError('Walk animation multiplier must be finite, in [1, 10]')
    dest = Path(output_dir) / 'private' / 'retimed_walk'
    dest.mkdir(parents=True, exist_ok=False)
    matchers = [p for p in stage.Traverse()
                if p.GetTypeName() == 'MotionMatching'
                and p.GetParent().GetName() == 'Walk']
    if not matchers:
        raise ValueError('No Walk MotionMatching prim found')
    paths = sorted({str(t) for p in matchers
                    for t in p.GetRelationship('inputs:clips').GetTargets()})
    if not paths:
        raise ValueError('Walk MotionMatching database has no animation clips')

    # Preserve the time domain of every non-walk animation, including Idle.
    untouched = {str(p.GetPath()): {a.GetName(): a.GetTimeSamples()
                 for a in p.GetAttributes()}
                 for p in stage.Traverse()
                 if p.GetTypeName() == 'SkelAnimation'
                 and str(p.GetPath()) not in paths}
    metadata = dict(version=1, method='walk_skelanimation_timesample_retime',
                    multiplier=multiplier,
                    graph_clip_input='inputs:clips (USD relationship)',
                    stage_edit_layer='session',
                    idle_command_seconds_unchanged=True,
                    non_walk_animation_times_unchanged=True,
                    runtime_speed_verified=False,
                    motion_matching_nodes=[str(p.GetPath()) for p in matchers],
                    clips=[])
    for index, prim_path in enumerate(paths):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or prim.GetTypeName() != 'SkelAnimation':
            raise ValueError('Walk clip is not a SkelAnimation: ' + prim_path)
        payload_spec = next((sp for sp in prim.GetPrimStack()
                             if sp.payloadList.prependedItems), None)
        if payload_spec is None:
            raise ValueError('Expected a source animation payload: ' + prim_path)
        payloads = payload_spec.payloadList.prependedItems
        if len(payloads) != 1:
            raise ValueError('Expected exactly one animation payload: ' + prim_path)
        payload = payloads[0]
        if payload.layerOffset.offset != 0:
            raise ValueError('Nonzero source animation offset is unsupported')
        source = Path(Sdf.ComputeAssetPathRelativeToLayer(
            payload_spec.layer, payload.assetPath)).resolve()
        source_sha = _sha(source)
        source_stage = Usd.Stage.Open(str(source))
        if not source_stage:
            raise ValueError('Cannot open source animation: ' + str(source))
        # Flatten the private copy, preserving all joint names, values and USD
        # metadata while making asset dependencies explicit in the copied layer.
        layer = source_stage.Flatten()
        replacements = []
        def inspect(path):
            for t in layer.ListTimeSamplesForPath(path):
                replacements.append((path, t,
                                     layer.QueryTimeSample(path, t)))
        layer.Traverse(Sdf.Path.absoluteRootPath, inspect)
        if not replacements:
            raise ValueError('Walk source contains no time samples: ' + str(source))
        # Erase all old samples before writing, so old/new key collisions cannot
        # overwrite values while compressing the time domain.
        for path, t, value in replacements:
            layer.EraseTimeSample(path, t)
        for path, t, value in replacements:
            layer.SetTimeSample(path, t / multiplier, value)
        if layer.HasStartTimeCode():
            layer.startTimeCode /= multiplier
        if layer.HasEndTimeCode():
            layer.endTimeCode /= multiplier
        copied = dest / ('%02d_' % index + source.name)
        if not layer.Export(str(copied)):
            raise ValueError('Could not export retimed walk animation')
        retimed = Sdf.Layer.FindOrOpen(str(copied))
        for path, t, value in replacements:
            if retimed.QueryTimeSample(path, t / multiplier) != value:
                raise AssertionError('Animation values changed during retiming')
        expected = {a.GetName(): [t / multiplier for t in a.GetTimeSamples()]
                    for a in prim.GetAttributes()}
        # The original payload may carry a layer offset. Keep it; the new file
        # carries the speed change, and all graph relationships keep their paths.
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            prim.GetPayloads().SetPayloads([Sdf.Payload(
                str(copied), payload.primPath, payload.layerOffset)])
        for name, times in expected.items():
            actual = prim.GetAttribute(name).GetTimeSamples()
            if len(actual) != len(times) or any(
                    abs(a-b) > 1e-7 for a, b in zip(actual, times)):
                raise AssertionError('Retimed payload did not compose: ' + prim_path)
        if _sha(source) != source_sha:
            raise AssertionError('Original animation asset changed')
        metadata['clips'].append(dict(
            prim_path=prim_path, source=str(source), source_sha256=source_sha,
            copied_asset=str(copied), copied_sha256=_sha(copied),
            time_sample_count=len(replacements),
            source_time_codes_per_second=source_stage.GetTimeCodesPerSecond(),
            authored_time_range_before=[min(t for _, t, _ in replacements),
                                       max(t for _, t, _ in replacements)],
            authored_time_range_after=[min(t for _, t, _ in replacements)/multiplier,
                                      max(t for _, t, _ in replacements)/multiplier]))
    for prim_path, attrs in untouched.items():
        prim = stage.GetPrimAtPath(prim_path)
        if any(prim.GetAttribute(n).GetTimeSamples() != ts for n, ts in attrs.items()):
            raise AssertionError('Non-walk animation time samples changed')
    for matcher in matchers:
        if any(str(t) not in paths for t in
               matcher.GetRelationship('inputs:clips').GetTargets()):
            raise AssertionError('MotionMatching clip relationship changed')
    metadata['clip_count'] = len(metadata['clips'])
    (dest / 'retime_manifest.json').write_text(
        json.dumps(metadata, indent=2) + '\n')
    return metadata


def create_retimed_biped(source_biped, output_dir, multiplier, *, clip_retimer=None):
    """Build an overlay for the original loader before its first graph binding.

    This avoids relying on invalidation of an already compiled MotionMatching
    database. The derived Biped retains the original graph/skeleton through a
    read-only sublayer, with only walk payloads overridden to private copies.
    """
    from pxr import Sdf, Usd

    source = Path(source_biped).resolve()
    source_sha = _sha(source)
    source_stage = Usd.Stage.Open(str(source))
    if not source_stage:
        raise ValueError('Cannot open source biped: ' + str(source))
    metadata = (clip_retimer or retime_walk_clips)(source_stage, output_dir, multiplier)
    overlay = Path(output_dir) / 'private' / 'retimed_walk' / 'Biped_Setup_retimed.usda'
    if not source_stage.GetSessionLayer().Export(str(overlay)):
        raise ValueError('Cannot export private retimed Biped overlay')
    derived = Sdf.Layer.FindOrOpen(str(overlay))
    derived.subLayerPaths = [str(source)]
    derived.Save()
    overlay_stage = Usd.Stage.Open(str(overlay))
    keys = ('defaultPrim', 'upAxis', 'metersPerUnit', 'timeCodesPerSecond',
            'framesPerSecond', 'startTimeCode', 'endTimeCode')
    preserved = {}
    for key in keys:
        value = source_stage.GetMetadata(key)
        if value is not None:
            overlay_stage.SetMetadata(key, value)
            preserved[key] = value
    overlay_stage.GetRootLayer().Save()
    # Reopen the derived asset, rather than merely checking the in-memory stage.
    reopened = Usd.Stage.Open(str(overlay))
    for record in metadata['clips']:
        expected = source_stage.GetPrimAtPath(record['prim_path'])
        actual = reopened.GetPrimAtPath(record['prim_path'])
        if not actual or actual.GetTypeName() != 'SkelAnimation':
            raise AssertionError('Derived Biped lost a walk animation')
        for attr in expected.GetAttributes():
            candidate = actual.GetAttribute(attr.GetName())
            times = attr.GetTimeSamples()
            if candidate.GetTimeSamples() != times or any(
                    candidate.Get(t) != attr.Get(t) for t in times):
                raise AssertionError('Derived Biped walk samples differ')
    if _sha(source) != source_sha:
        raise AssertionError('Original Biped asset changed')
    metadata.update(biped_source=str(source), biped_source_sha256=source_sha,
                    derived_biped=str(overlay), derived_biped_sha256=_sha(overlay),
                    derived_biped_metadata=preserved,
                    loader_mode='derived_biped_before_first_graph_binding')
    (overlay.parent / 'retime_manifest.json').write_text(
        json.dumps(metadata, indent=2) + '\n')
    return str(overlay), metadata
