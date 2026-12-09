"""Private observer camera: choose clear sight lines without changing observations."""
import math
import numpy as np

class InspectionCamera:
    def __init__(self):
        self.index = 0
        self.eye = None
        self.options = [(0,1.6,1.3),(0,.85,1.3),(0,1.1,.85),
            (math.pi/4,1.3,1.3),(-math.pi/4,1.3,1.3),
            (math.pi/2,1.3,1.3),(-math.pi/2,1.3,1.3),
            (math.pi,1.3,1.3),(0,2.,1.),(0,.75,.7)]

    def choose(self, center, yaw, blocked):
        center=np.asarray(center,dtype=float)
        forward=np.array([math.cos(yaw),math.sin(yaw),0.])
        lateral=np.array([-forward[1],forward[0],0.])
        # Sample body extent, not just a single ray to its centroid.
        targets=[center,center+forward*.25,center-forward*.25,
                 center+lateral*.18,center-lateral*.18,center+[0,0,.18]]
        def count(eye):
            return sum(bool(blocked(eye,t)) for t in targets)
        candidates=[]
        for i,(angle,height,distance) in enumerate(self.options):
            direction=np.array([math.cos(yaw+angle),math.sin(yaw+angle),0.])
            eye=center-direction*distance+[0,0,height]
            hits=count(eye)
            score=100*hits+.2*i+(0 if i==self.index else 1.)
            candidates.append((score,i,eye,hits))
        _,index,eye,hits=min(candidates,key=lambda x:x[0])
        # Smooth ordinary movement only when the interpolated sight line stays clear.
        if self.eye is not None:
            smooth=self.eye*.65+eye*.35
            if count(smooth)<=hits:
                eye=smooth
        self.index=index
        self.eye=eye.copy()
        return eye,center+forward*.2,dict(selected_index=index,
            default_blocked_rays=candidates[0][3], selected_blocked_rays=count(eye),
            ray_count=len(targets),eye=eye.tolist(),all_candidates_occluded=all(c[3]>0 for c in candidates))
