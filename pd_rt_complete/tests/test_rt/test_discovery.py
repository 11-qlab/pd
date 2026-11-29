from purediscover_rt.rt_discovery import RTProblem,discover_rt

def test_analytic_candidate():
    r=discover_rt(RTProblem(domain="analytic"))
    assert r["ok"] and r["candidates"][0]["status"]=="UNPROVEN"

def test_invalid_domain():
    assert not discover_rt(RTProblem(domain="unknown"))["ok"]
