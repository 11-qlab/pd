import json
from pathlib import Path

def write_json(data,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return p

def markdown_report(data):
    lines=["# PureDiscover RT Report","",f"- Domain: `{data.get('domain','unknown')}`",
           f"- Candidates: {len(data.get('candidates',[]))}","",
           "> Finite numerical checks do not prove RH.",""]
    for c in data.get("candidates",[]):
        lines += [f"## {c['id']}: {c['name']}","",f"- Status: **{c['status']}**",
                  f"- Strategy: {c['strategy']}","",c["hypothesis"],""]
    return "\n".join(lines)

def write_report(data,directory):
    d=Path(directory); d.mkdir(parents=True,exist_ok=True)
    jp=write_json(data,d/"results.json"); mp=d/"report.md"
    mp.write_text(markdown_report(data),encoding="utf-8")
    return jp,mp
