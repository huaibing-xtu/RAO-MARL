"""Inference adapter for user-generated checkpoints; no weights are distributed."""
from pathlib import Path
import json
import numpy as np
import torch
from .algorithm import MABCQRetainLagV3

class RAOPolicy:
    """Local proposals, centralized joint ranking, saved training time budget."""
    def __init__(self,checkpoint,stats_path,device="cpu"):
        root=Path(__file__).resolve().parents[1]
        cfg=json.loads((root/"configs/simplified_rao.json").read_text(encoding="utf-8"))
        constructor=dict(cfg["constructor"]);constructor["device"]=device
        self.model=MABCQRetainLagV3(**constructor)
        self.model.load(str(checkpoint))
        self.model.actor.eval();self.model.behavior.eval()
        self.stats=json.loads(Path(stats_path).read_text(encoding="utf-8-sig"))
        self.reset()

    def reset(self):
        self.t=0

    @torch.no_grad()
    def __call__(self,obs,state):
        stats,m=self.stats,self.model
        o=(np.asarray(obs,dtype=np.float32)-np.asarray(stats["obs_mean"]).squeeze(0))/(
            np.asarray(stats["obs_std"]).squeeze(0)+1e-8)
        s=(np.asarray(state,dtype=np.float32)-np.asarray(stats["state_mean"]).squeeze(0))/(
            np.asarray(stats["state_std"]).squeeze(0)+1e-8)
        budgets=stats["timestep_cost_budgets"]
        b=float(np.asarray(budgets[min(self.t,len(budgets)-1)]).reshape(-1)[0])
        self.t+=1
        o=torch.as_tensor(o,dtype=torch.float32,device=m.device).unsqueeze(0)
        s=torch.as_tensor(s,dtype=torch.float32,device=m.device).unsqueeze(0)
        b=torch.tensor([[b]],dtype=torch.float32,device=m.device)
        # K>1 samples latent variables even though deterministic=True is passed.
        return m._joint_action_from_local(o,s,use_target=False,deterministic=True,
                    num_candidates=20,state_budget=b)[0].cpu().numpy()

def droop_action(env):
    """Original fixed classical comparator; not part of the learned policy."""
    buses=env.powergrid.sgen.bus.to_numpy().astype(int)
    error=1-np.asarray(env._get_res_bus_v())[buses]
    return np.clip(10*np.where(abs(error)<=.005,0,error),-.8,.8)
