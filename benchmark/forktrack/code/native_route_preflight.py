"""Check native route points and dense continuous segments; never move endpoints."""
import math

def validate_native_route(points, geometry, spacing_m=0.03125):
    if not math.isfinite(spacing_m) or not 0 < spacing_m <= 0.03125:
        raise ValueError('Invalid route audit sampling distance')
    if len(points)<2:raise ValueError('Native route requires two points')
    records=[]
    for segment,(a,b) in enumerate(zip(points,points[1:])):
        a=[float(v) for v in a];b=[float(v) for v in b]
        if len(a)!=3 or len(b)!=3 or not all(math.isfinite(v) for v in a+b):
            raise ValueError('Invalid native route coordinate')
        n=max(1,math.ceil(math.dist(a,b)/spacing_m))
        for k in range(n):
            start=[a[i]+(b[i]-a[i])*k/n for i in range(3)]
            end=[a[i]+(b[i]-a[i])*(k+1)/n for i in range(3)]
            valid=geometry.path_is_valid(start,end)
            if type(valid) is not bool:raise TypeError('Geometry result must be bool')
            if not valid:
                return dict(passed=False,segment=segment,subsegment=k,start=start,end=end,
                    diagnostic=geometry.last_path_diagnostic,checked=len(records)+1,
                    spacing_m=spacing_m,route_modified=False)
            records.append((segment,k))
    return dict(passed=True,checked=len(records),spacing_m=spacing_m,route_modified=False)
