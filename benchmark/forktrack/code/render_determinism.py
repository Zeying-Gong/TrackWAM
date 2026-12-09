"""Explicit native render setting for a bounded BFT determinism experiment."""
import math

KEY='/rtx/post/tonemap/dither'

def disable_tonemap_dither(settings):
    before=settings.get(KEY)
    if isinstance(before,bool) or not isinstance(before,(int,float)) or not math.isfinite(before) or not 0<=before<=.02:
        raise ValueError('Native tone-map dither setting unavailable or invalid')
    settings.set(KEY,0.)
    after=settings.get(KEY)
    if isinstance(after,bool) or not isinstance(after,(int,float)) or after!=0.:
        raise RuntimeError('Native tone-map dither change did not take effect')
    return dict(version=1,setting=KEY,before=float(before),after=float(after),
                scope='Native renderer quantization dither only; all camera views',
                camera_geometry_unchanged=True,pixel_postprocessing=False,
                actual_shared_history_certified=False)
