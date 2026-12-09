"""JSON-lines policy process: safe stationary baseline, no simulator imports."""
import json
import sys

for line in sys.stdin:
    obs = json.loads(line)
    if set(obs) != {'rgb', 'timestamp', 'task', 'instruction', 'reference_rgb'}:
        raise ValueError('Unexpected observation field')
    print(json.dumps({'velocity': [0, 0, 0], 'target_pixel': None}), flush=True)
