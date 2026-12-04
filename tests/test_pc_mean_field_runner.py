"""A2 planner, checkpoint and hypothesis regressions on small fixtures."""

from collections import Counter

import pytest

from benchmarks import pc_mean_field_reporting as reporting
from benchmarks import pc_mean_field_runner as runner


def small_plan():
    states = {
        label: {
            "id": label,
            "system": "gray_scott",
            "N": n,
            "basis": "periodic",
            "method": "cn",
            "rtol": tol,
            "relative_fluctuation": score,
        }
        for label, n, tol, score in (
            ("x", 8, 1e-4, 0.3),
            ("y", 8, None, 0.0),
            ("z", 8, 1e-6, 0.29),
            ("q", 16, None, 0.0),
        )
    }
    steps = {label + "/3.0": {"state": label, "step": "3.0", "h_rho": 3.0} for label in states}
    items = [[key, "solve", arm, "gaussian"] for key in steps for arm in runner.ARMS]
    return {
        "steps": steps,
        "states": states,
        "items": items,
        "canaries": items[:4],
        "triage": {"H8b_eligible": [{"system": "gray_scott", "N": 8, "states": 0}]},
    }


def record(item, *, canary, count=1):
    return {
        "id": runner.item_id(item),
        "item": item,
        "canary": canary,
        "iterations": count,
        "physical_relative_residual": 0.0,
        "physical_converged": True,
        "converged": True,
        "breakdown": False,
        "status": None,
        "classification": "valid",
        "rhs_zero": False,
        "relative_frobenius_defect": 0.0,
    }


def test_freeze_gray_scott_matches_entire_case_and_keeps_runner_up():
    choices = runner.freeze_probes(small_plan()["states"].values())
    assert len(choices) == 1
    assert choices[0]["visited"] == "x"
    assert choices[0]["runner_up"] == "z"
    assert choices[0]["homogeneous"] == "y"
    assert choices[0]["score_gap"] == pytest.approx(0.01)


def test_reference_fallback_and_resume_never_repeat_pooled():
    plan = small_plan()
    canary = [record(x, canary=True) for x in plan["canaries"]]
    pooled_item = record(plan["items"][-1], canary=False)
    unpooled_item = record(plan["items"][-2], canary=False)
    altered = [q.copy() for q in canary]
    altered[-1]["iterations"] = 2
    jobs = {
        (1, 0): ({"status": "incomplete canary"}, canary[:1]),
        (1, 1): ({"status": "complete"}, canary + [pooled_item]),
        (2, 0): ({"status": "complete"}, altered + [unpooled_item]),
    }
    reference, table, pooled = runner.pool_jobs(plan, jobs)
    assert reference == (1, 1)
    assert [r["pooled"] for r in table] == [False, True, False]
    assert table[-1]["H1_identical"] is False
    assert list(pooled) == [pooled_item["id"]]
    pending = {runner.item_id(x) for x in plan["items"]} - pooled.keys()
    shards = runner.shard(plan, pending, smoke=True)
    assert Counter(runner.item_id(plan["items"][i]) for s in shards for i in s) == Counter(pending)
    assert unpooled_item["id"] in pending


def test_planner_completeness_is_per_hypothesis():
    plan = small_plan()
    pooled = {
        runner.item_id(x): record(x, canary=False) for x in plan["items"] if x[2] == "mean_field"
    }
    h, status, _ = reporting.hypotheses(plan, pooled, None)
    assert status["H1"]["state"] == "complete"
    assert status["H2"]["state"] == "incomplete"
    assert h["H1"]["supported"] is True
    assert h["H8b"]["state"] == "not assessable"
    assert h["H8b"]["supported"] is None
    assert h["decision"]["state"] == h["H6"]["state"] == "laptop"


def test_empty_h8b_groups_never_support():
    plan = small_plan()
    plan["triage"]["H8b_eligible"] = []
    h, _, _ = reporting.hypotheses(plan, {}, None)
    assert h["H8b"] == {"state": "not assessable", "supported": None, "eligible_states": []}


def test_checkpoint_inventory_refuses_changed_bytes(tmp_path):
    p = tmp_path / "example.json"
    runner.dump(p, {"integer": 1})
    runner.write_sums(tmp_path, ("example.json",))
    assert runner.verify_sums(tmp_path) == 1
    p.write_text("{}\n")
    with pytest.raises(ValueError, match="Invalid digest"):
        runner.verify_sums(tmp_path)


def test_budget_recovery_retains_only_durable_lines(tmp_path, monkeypatch):
    plan = tmp_path / "plan"
    plan.mkdir()
    runner.dump(plan / "enumeration.json", {"test": True})
    runner.write_sums(plan, ("enumeration.json",))
    out = tmp_path / "worker"
    out.mkdir()
    (out / "checkpoint.jsonl").write_bytes(b'{"earlier":1}\n{"partial"')
    monkeypatch.setenv("GITHUB_RUN_ID", "45")
    monkeypatch.setattr(runner, "code_blobs", lambda: {"test": "123"})
    runner.recover_checkpoint(plan, out, 0, 124)
    meta, rows = runner.checkpoint_rows(out, runner.analysis.sha(plan / "enumeration.json"))
    assert meta["status"] == "outer watchdog stop"
    assert rows == [{"earlier": 1}]


def test_h6_sessions_are_pinned_to_order_and_elapsed_gap():
    plan = small_plan()
    pooled = {runner.item_id(x): record(x, canary=False) for x in plan["items"]}
    digest = runner.sha_bytes((runner.canonical(plan) + "\n").encode())
    a = runner.analysis
    stats = {"samples": 50, "median": 1.0, "iqr": 0.1}
    provenance = a.LAPTOP_VERSIONS | {
        "host": a.LAPTOP,
        "cpu_model": "AMD Ryzen 7 5800H",
        "backend": "cpu",
        "x64": True,
    }
    cost = {
        "stage": "laptop_apply_cost",
        "provenance": provenance,
        "plan_sha256": digest,
        "records": [
            {
                "system": "gray_scott",
                "N": n,
                "basis": "periodic",
                "method": arm,
                "apply": stats,
                "matvec": stats,
            }
            for n in (8, 16)
            for arm in runner.ARMS
        ],
    }
    first = cost | {"session": 1, "started_utc": "2026-01-01T10:00:00+00:00"}
    second = cost | {"session": 2, "started_utc": "2026-01-01T10:30:00+00:00"}
    h, _, _ = reporting.hypotheses(plan, pooled, [first, second])
    assert h["H6"]["supported"] is True
    assert h["H6"]["sessions"]["1"]["time_state"] == "vacuous"
    with pytest.raises(ValueError, match="separated sessions"):
        reporting.hypotheses(plan, pooled, [first, second | {"started_utc": first["started_utc"]}])


def test_interleaved_apply_cost_at_n8(tmp_path):
    import jax

    from benchmarks import pc_mean_field_study as study

    if not jax.config.jax_enable_x64 or not runner.analysis.is_laptop_environment(
        study.environment()
    ):
        pytest.skip("timing smoke requires the pinned laptop environment")
    plan = {"states": {"tiny": {"system": "hopf", "N": 8, "basis": "periodic"}}}
    out = tmp_path / "session.json"
    runner.apply_session(plan, 1, out)
    recorded = runner.load(out)
    timed = runner.analysis.laptop_timing_index(recorded)
    assert set(timed) == {
        ("hopf", 8, "periodic", arm) for arm in study.measurement_methods(8, "periodic")
    }
    assert len(recorded["order"]) == 50
    sequence = [tuple(row[-1]) for row in recorded["order"]]
    assert len(set(sequence)) > 1
    assert all(
        set(order) == {"matvec", *study.measurement_methods(8, "periodic")} for order in sequence
    )


def test_published_canary_is_the_verified_prefix(tmp_path):
    saved = tmp_path / "checkpoint.jsonl"
    prefix = b'{"canary":true,"id":"fixed"}\n'
    saved.write_bytes(prefix)
    out = tmp_path / "canary"
    runner.publish_canary(out, saved, {"plan_sha256": "plan"}, runner.sha_bytes(prefix))
    assert out.with_suffix(".ready").is_file()
    saved.write_bytes(prefix + b'{"canary":false}\n')
    meta, canary = runner.checkpoint_rows(out, "plan")
    assert meta["status"] == "canary complete"
    assert canary == [{"canary": True, "id": "fixed"}]
