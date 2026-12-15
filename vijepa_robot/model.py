"""Synthetic, action-conditioned JEPA with a supervised Vietnamese goal encoder."""
import argparse, json, math, random, subprocess
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
BUDGETS=dict(micro=100_000,tiny=500_000,nano=2_000_000,small=10_000_000,edge=18_000_000,base=110_000_000)
DELTAS=torch.tensor([[0,0],[0,.1],[0,-.1],[-.1,0],[.1,0]],dtype=torch.float32)
def width(budget):
    # actual topology: h*h + 180*h + 360 trainable scalars
    h=(math.isqrt(180**2+4*(budget-360))-180)//2
    assert h*h+180*h+360<=budget
    return h
def state(xy):
    x,y=xy.unbind(-1)
    return torch.stack([x,y,x,1-x,y,1-y,x*x,y*y],-1)
class World(nn.Module):
    def __init__(self,profile):
        super().__init__()
        self.profile=profile
        h=width(BUDGETS[profile])
        self.enc=nn.Sequential(nn.Linear(8,h),nn.ReLU(),nn.Linear(h,32))
        self.pred=nn.Sequential(nn.Linear(37,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,32))
        self.goal=nn.Sequential(nn.Linear(35,h),nn.ReLU(),nn.Linear(h,32))
        self.dec=nn.Linear(32,8)
        assert sum(p.numel() for p in self.parameters())==h*h+180*h+360
    def predict(self,z,a):
        return self.pred(torch.cat((z,F.one_hot(a,5).float()),-1))
    def target(self,s,lang):
        return self.goal(torch.cat((s,lang),-1))
def fixture():
    return json.loads(subprocess.check_output(["node",str(ROOT/"commands.cjs"),"--fixtures"],text=True))
def batch(rows,n,g):
    ids=torch.randint(len(rows),(n,),generator=g)
    a=torch.tensor([rows[i]["action"] for i in ids])
    lang=torch.tensor([rows[i]["features"] for i in ids],dtype=torch.float32)
    xy=.15+.7*torch.rand((n,2),generator=g)
    return state(xy),a,lang,state((xy+DELTAS[a]).clamp(0,1))
def objective(m,s,a,lang,target):
    z=m.enc(s); t=m.enc(target)
    prediction=F.mse_loss(m.predict(z,a),t.detach())
    goal=F.mse_loss(m.target(s,lang),t.detach())
    recon=F.mse_loss(m.dec(z),s)+F.mse_loss(m.dec(t),target)
    variance=F.relu(.2-(t.var(0,unbiased=False)+1e-4).sqrt()).mean()
    return prediction+goal+2*recon+.1*variance
@torch.no_grad()
def diagnostics(m,rows):
    s,a,lang,t=batch(rows,256,torch.Generator().manual_seed(73))
    z=m.enc(t); sv=torch.linalg.svdvals(z-z.mean(0)); p=sv/sv.sum().clamp_min(1e-12)
    rank=torch.exp(-(p*p.clamp_min(1e-12).log()).sum()).item() if sv.sum()>1e-12 else 0.
    candidates=torch.stack([m.predict(m.enc(s),torch.full_like(a,k)) for k in range(5)],1)
    chosen=((candidates-m.target(s,lang)[:,None])**2).mean(-1).argmin(-1)
    return dict(synthetic_loss=objective(m,s,a,lang,t).item(),latent_std=z.std(0).mean().item(),effective_rank=rank,synthetic_action_accuracy=(chosen==a).float().mean().item())
def train(args):
    if args.steps<1: raise ValueError("steps must be positive")
    torch.manual_seed(42); torch.set_num_threads(args.threads)
    m=World(args.profile); rows=fixture(); g=torch.Generator().manual_seed(42)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    for _ in range(args.steps):
        loss=objective(m,*batch(rows,args.batch,g)); opt.zero_grad(); loss.backward(); opt.step()
    d=diagnostics(m,rows)
    torch.save({"profile":args.profile,"state":m.state_dict(),"format":1,"diagnostics":d},args.out)
    print(json.dumps(d))
def load(path):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["format"]!=1: raise ValueError("format")
    m=World(ck["profile"]); m.load_state_dict(ck["state"]); return m.eval()
@torch.no_grad()
def plan(args):
    r=json.loads(subprocess.check_output(["node",str(ROOT/"commands.cjs"),args.command],text=True))
    if not r["valid"] or r["action"]==0:
        print(json.dumps({"mode":"simulation","action":0,"reason":"stop or unsupported command"})); return
    m=load(args.checkpoint); s=state(torch.tensor([[.5,.5]]))
    z=m.enc(s).repeat(5,1); goal=m.target(s,torch.tensor([r["features"]]))
    scores=((m.predict(z,torch.arange(5))-goal)**2).mean(-1)
    if not torch.isfinite(scores).all(): raise ValueError("invalid model")
    proposed=int(scores.argmin()); allowed=proposed if proposed==r["action"] else 0
    print(json.dumps({"mode":"simulation","proposed":proposed,"action":allowed,"command":r,"scores":scores.tolist()},ensure_ascii=False))
def quant_row(row):
    scale=max(float(row.abs().mean()),1e-8)
    q=(row/scale).round().clamp(-1,1).to(torch.int64)+1
    out=bytearray((len(q)+3)//4)
    for i,v in enumerate(q.tolist()):out[i//4]|=v<<(2*(i%4))
    return bytes(out),scale
def export(args):
    m=load(args.checkpoint)
    layers=[m.enc[0],m.enc[2],m.pred[0],m.pred[2],m.pred[4],m.goal[0],m.goal[2],m.dec]
    path=Path(args.out)
    def arr(f,t,n,vals):
        f.write("static const "+t+" "+n+"[] = {\n")
        for i in range(0,len(vals),32):f.write(",".join(vals[i:i+32])+",\n")
        f.write("};\n")
    def fl(x):
        if not math.isfinite(x):raise ValueError("nonfinite weight")
        return format(float(x),".9e")+"f"
    with path.open("w",encoding="ascii") as f:
        f.write("#pragma once\n#include \"core.h\"\n")
        init=[]
        for i,l in enumerate(layers):
            name="vr_l"+str(i); packed=[]; scales=[]
            for row in l.weight.detach():
                b,s=quant_row(row); packed.extend(b); scales.append(s)
            arr(f,"uint8_t",name+"_w",list(map(str,packed)))
            arr(f,"float",name+"_s",list(map(fl,scales)))
            arr(f,"float",name+"_b",list(map(fl,l.bias.detach().tolist())))
            init.append("{"+f"{l.in_features},{l.out_features},{name}_w,sizeof({name}_w),{name}_s,{name}_b"+"}")
        f.write("static const vr_model vr_weights = {"+",".join(init)+"};\n")
        f.write("#define VR_HIDDEN "+str(width(BUDGETS[m.profile]))+"\n")
    print(json.dumps({"header":str(path),"profile":m.profile,"trainable_parameters":sum(p.numel() for p in m.parameters())}))
def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("profiles")
    t=sub.add_parser("train"); t.add_argument("--profile",choices=BUDGETS,default="micro");t.add_argument("--steps",type=int,default=200);t.add_argument("--batch",type=int,default=32);t.add_argument("--threads",type=int,default=2);t.add_argument("--out",required=True)
    q=sub.add_parser("plan");q.add_argument("--checkpoint",required=True);q.add_argument("--command",required=True)
    e=sub.add_parser("export");e.add_argument("--checkpoint",required=True);e.add_argument("--out",required=True)
    a=p.parse_args()
    if a.cmd=="profiles":
        print(json.dumps({k:{"width":width(b),"parameters":width(b)**2+180*width(b)+360,"budget":b} for k,b in BUDGETS.items()},indent=2))
    else:{"train":train,"plan":plan,"export":export}[a.cmd](a)
if __name__=="__main__":main()
