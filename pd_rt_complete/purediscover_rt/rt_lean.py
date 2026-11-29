import shutil,subprocess
from dataclasses import dataclass
from pathlib import Path

@dataclass
class LeanResult:
    available: bool
    checked: bool
    returncode: int | None
    output: str

def lean_available(): return shutil.which("lake") is not None or shutil.which("lean") is not None

def check_lean_file(path,timeout=120):
    p=Path(path)
    if not p.is_file(): return LeanResult(lean_available(),False,None,f"File not found: {p}")
    lake=shutil.which("lake"); lean=shutil.which("lean")
    cmd=[lake,"env","lean",str(p)] if lake else ([lean,str(p)] if lean else None)
    if cmd is None: return LeanResult(False,False,None,"Lean 4 not found on PATH.")
    try: run=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout,check=False)
    except subprocess.TimeoutExpired: return LeanResult(True,False,None,"Lean check timed out.")
    output=(run.stdout+"\n"+run.stderr).strip()
    has_sorry="sorry" in p.read_text(encoding="utf-8")
    if has_sorry: output+="\nRejected as proof-quality: source contains `sorry`."
    return LeanResult(True,run.returncode==0 and not has_sorry,run.returncode,output)
