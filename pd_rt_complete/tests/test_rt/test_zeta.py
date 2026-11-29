from purediscover_rt.rt_symbolic import check_dirichlet_series_domain,check_euler_product_domain

def test_convergence_domains():
    assert check_dirichlet_series_domain(1.01)
    assert not check_dirichlet_series_domain(1.0)
    assert not check_dirichlet_series_domain(0.5)
    assert check_euler_product_domain(2.0)
    assert not check_euler_product_domain(0.5)
