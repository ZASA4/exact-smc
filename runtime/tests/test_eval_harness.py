from exact_smc.eval_runner import run_all_evals

EXPECTED_DOMAINS = {"json_schema", "sql_select", "tool_dsl", "typed_ast", "linear_interval"}
EXPECTED_METHODS = {
    "greedy",
    "local_masking",
    "exact_smc_n64",
    "twisted_smc_n64",
    "adaptive_smc",
    "tree_spec_depth6_smc",
}


def test_five_domain_six_method_eval_harness():
    report = run_all_evals(trials=128, seed=42)
    domains = report["domains"]
    assert report["num_methods"] == 6
    assert report["num_domains"] == 5
    assert set(domains.keys()) == EXPECTED_DOMAINS

    for name, entry in domains.items():
        methods = entry["methods"]
        assert set(methods.keys()) == EXPECTED_METHODS
        greedy = methods["greedy"]
        local = methods["local_masking"]

        for mname in ("exact_smc_n64", "twisted_smc_n64", "adaptive_smc", "tree_spec_depth6_smc"):
            m = methods[mname]
            assert m["semantic_soundness"] == 1.0, f"{name}/{mname}: soundness < 1.0"
            assert m["semantic_violations"] == 0, f"{name}/{mname}: violations > 0"
            assert m["tvd"] < greedy["tvd"], f"{name}/{mname}: tvd >= greedy"
            assert m["tvd"] < local["tvd"], f"{name}/{mname}: tvd >= local"
            assert m["trap_avoidance_rate"] > greedy["trap_avoidance_rate"], f"{name}/{mname}: trap <= greedy"
            assert m["trap_avoidance_rate"] > local["trap_avoidance_rate"], f"{name}/{mname}: trap <= local"

        assert methods["twisted_smc_n64"]["del_moral_z_rel_err"] < 0.01
        assert methods["adaptive_smc"]["compute_savings_pct"] > 0.0
        assert methods["tree_spec_depth6_smc"]["compute_savings_pct"] > 0.0
