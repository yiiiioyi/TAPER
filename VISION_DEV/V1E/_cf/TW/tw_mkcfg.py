#!/usr/bin/env python3
# DEVELOPMENT - NOT SEALED.  TW config writer.  usage: tw_mkcfg.py <kind> <variant> <gpu> <tag> [smoke]
import copy, hashlib, json, sys
from pathlib import Path
V = Path("/path/to/workspace/VISION_DEV/V1E")
TW = V / "_cf/TW"
kind, var, gpu, tag = sys.argv[1:5]
smoke = len(sys.argv) > 5 and sys.argv[5] == "smoke"
(TW / "cfg").mkdir(exist_ok=True)
if kind == "pi05":
    c = json.loads((V / "_cf/FU/cfg/FU_P_BASE.json").read_text())
    tiers = json.loads((V / "_cf/FU/cfg/FU_P_TAPER.json").read_text())["configs"]
    tiers = [t for t in tiers if t["name"] != "base"]
    if smoke:
        tiers = [dict(tiers[0], inits=[20])]
    c.update(_note="TW (W1 twin canonicalization, development): %s" % tag, configs=tiers, gpu_index=int(gpu),
             tag=tag, out=str(TW / "runs" / tag / (tag + ".jsonl")), _tw_kind="pi05", _tw_variant=var,
             _template=str(V / "_cf/FU/cfg/FU_P_BASE.json"))
    c.pop("_n_expected", None)
else:
    tpl = json.loads((V / "_cf/FU/cfg/FU_O_A.json").read_text())
    tiers = [dict(name=t["name"], inits=t["inits"]) for t in tpl["tiers"] if t["name"] != "base"]
    c = dict(label="DEVELOPMENT - NOT SEALED", tag=tag, out_dir=str(TW / "runs" / tag), cuda=str(gpu),
             tiers=tiers, arms=var.split(","), _tw_kind="oft", _tw_variant=var)
    if smoke:
        c.update(tiers=[dict(tiers[0], inits=[20])], tasks=[0, 1])
p = TW / "cfg" / (tag + ".json")
c["config_path"] = str(p)
if p.exists():
    raise SystemExit("exists %s" % p)
p.write_text(json.dumps(c, indent=1))
print(p, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
