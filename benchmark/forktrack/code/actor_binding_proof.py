"""Fail-closed actual-prim command binding evidence for sparse DT recipes."""
from pathlib import Path
import hashlib,json,os,tempfile

def _expected_commands(commands):
    return [str(c.get("cmd", "")) + " " + " ".join(str(p) for p in c.get("params", [])) for c in commands]

def capture(episode, paths, stage, find_skelroot, destination):
    chars=episode["characters"]
    names=set(chars["spawn_positions"])
    if names!=set(chars["commands"]) or names!=set(paths) or len(set(paths.values()))!=len(paths):
        raise RuntimeError("Character command/spawn/prim mapping is not one-to-one")
    rows=[]
    for name in chars["spawn_positions"]:
        actual_path=str(paths[name]);prim=stage.GetPrimAtPath(actual_path)
        if not prim or not prim.IsValid():
            raise RuntimeError("Actual spawned character prim missing: " + actual_path)
        skel=find_skelroot(prim)
        if skel is None or not str(skel.GetPath()).startswith(actual_path + "/"):
            raise RuntimeError("Skeleton is not under actual spawned character prim: " + actual_path)
        attr=skel.GetAttribute("omni:scripting:scriptData")
        actual=list(attr.Get() or []) if attr else []
        expected=_expected_commands(chars["commands"][name])
        if actual!=expected:
            raise RuntimeError("Command readback mismatch for " + name + " -> " + actual_path)
        rows.append({"authored_name":name,"actual_prim_path":actual_path,
                     "skeleton_path":str(skel.GetPath()),"expected_commands":expected,
                     "script_data_readback":actual})
    evidence={"schema_version":1,"episode_id":episode["episode_id"],
              "actor_command_binding":"by_spawned_prim_path_v1","verified":True,
              "bindings":rows}
    path=Path(destination);path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(evidence,indent=2,sort_keys=True)+"\n").encode()
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return hashlib.sha256(data).hexdigest()
