"""Explicit upstream GGUF inference. No mapping of Push-T actions to actuators."""
import argparse, subprocess
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--build",type=Path,required=True)
p.add_argument("--model",type=Path,required=True)
p.add_argument("--image",type=Path,required=True)
p.add_argument("--mode",choices=["embed","rollout"],default="embed")
a=p.parse_args()
exe=a.build/("jepa-embed" if a.mode=="embed" else "jepa-worldmodel")
if not exe.is_file() and exe.with_suffix(".exe").is_file():exe=exe.with_suffix(".exe")
for f in [exe,a.model,a.image]:
    if not f.is_file():p.error(f"missing {f}")
cmd=[str(exe.resolve()),"-m",str(a.model.resolve())]
cmd+=["-i",str(a.image.resolve()),"--pool","cls"] if a.mode=="embed" else ["--image",str(a.image.resolve()),"--random-actions","8"]
subprocess.run(cmd,check=True,timeout=300)
