"""Check dependencies, imports and configuration without training or simulation."""
from pathlib import Path
import importlib
import importlib.metadata
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    for name in ["numpy","torch","pandas","pandapower","scipy","networkx","numba"]:
        print(name,importlib.metadata.version(name))
    for name in ["seta.algorithm","seta.replay","seta.metrics","seta.environment",
                 "seta.split_environment","seta.policy"]:
        importlib.import_module(name)
    config=json.loads((ROOT/"configs/simplified_rao.json").read_text(encoding="utf-8"))
    c=config["constructor"]
    assert c["cost_weight_coef"]==0
    assert c["use_actor_filter_for_vae"] and c["use_actor_filter_for_actor"]
    assert (c["obs_dim"],c["state_dim"],c["n_agents"],c["act_dim"])==(50,144,6,1)
    assert config["epochs"]==24 and config["batch_size"]==256
    p=json.loads((ROOT/"configs/splits.json").read_text(encoding="utf-8"))
    assert len(p["train_days"])==300
    spans={}
    for key in ["train_days","validation_days","test_days"]:
        spans[key]=[(int(d)*480+p["hour"]*20+p["quarter"],
                     int(d)*480+p["hour"]*20+p["quarter"]+482) for d in p[key]]
    for i,a in enumerate(spans):
        for b in list(spans)[i+1:]:
            assert all(max(x[0],y[0])>=min(x[1],y[1])
                       for x in spans[a] for y in spans[b]),"Overlapping splits"
    print("PASS: imports, simplified configuration and physical split separation")
    print("No model loaded; no optimizer update; no environment instantiated")

if __name__=="__main__":
    main()
