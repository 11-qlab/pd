from purediscover_rt.rt_candidates import canonical_candidates
from purediscover_rt.rt_proof import proof_manifest,validate_proof_artifact

def test_manifest_not_proved():
    m=proof_manifest(canonical_candidates()[0].claim)
    assert m["proof_status"]=="NOT_PROVED" and not m["lean_checked"]

def test_missing_artifact(tmp_path):
    ok,_=validate_proof_artifact(tmp_path/"missing.lean")
    assert not ok
