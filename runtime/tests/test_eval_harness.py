from exact_smc.eval_runner import run_all_evals


def test_three_domain_eval_harness():
    report = run_all_evals(trials=128, seed=42)
    domains = report["domains"]
    assert set(domains.keys()) == {"json_schema", "tool_dsl", "typed_ast"}

    for name, entry in domains.items():
        methods = entry["methods"]
        greedy = methods["greedy"]
        local = methods["local_masking"]
        smc16 = methods["exact_smc_n16"]
        smc64 = methods["exact_smc_n64"]

        assert smc16["validity_rate"] == 1.0, f"{name}: smc16 validity < 1.0"
        assert smc16["semantic_violations"] == 0, f"{name}: smc16 violations > 0"
        assert smc64["validity_rate"] == 1.0, f"{name}: smc64 validity < 1.0"
        assert smc64["semantic_violations"] == 0, f"{name}: smc64 violations > 0"

        assert smc64["tvd"] < greedy["tvd"], f"{name}: smc64 tvd did not beat greedy"
        assert smc64["tvd"] < local["tvd"], f"{name}: smc64 tvd did not beat local"
        assert smc64["tvd"] < 0.05, f"{name}: smc64 tvd={smc64['tvd']} too high"

        assert smc64["trap_avoidance_rate"] > greedy["trap_avoidance_rate"], (
            f"{name}: smc64 trap avoidance did not beat greedy"
        )
        assert smc64["trap_avoidance_rate"] > local["trap_avoidance_rate"], (
            f"{name}: smc64 trap avoidance did not beat local"
        )
