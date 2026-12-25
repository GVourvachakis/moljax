import numpy as np

from benchmarks import pc_c1_stage1_points as points
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_c1_stage1_reference import LADDER
from benchmarks.pc_c1_stage1_wave import main


def test_precheck_seals_metadata_instead_of_state_arrays(monkeypatch, tmp_path):
    states = {
        level: {t: {field: np.ones((4, 4)) for field in points.FIELDS} for t in points.TARGETS}
        for level in LADDER
    }
    job = dict(id="ladder-64-42", size=64, seed=42)
    metadata = dict(job=job, status="complete", levels={"L8": {"seconds": 1.0}})
    reference = tmp_path / "reference"
    reference.mkdir()
    write_json(reference / "reference.json", metadata)
    for index in range(24):
        baseline = tmp_path / "50727216354" / f"pc-c1-b-{index}"
        baseline.mkdir(parents=True)
        write_json(baseline / "trajectory.json", {"cell": dict(size=64, seed=42, rtol=1e-4, key=str(index))})
    historical = tmp_path / "50797057691" / "pc-c1-a5-ref-64-42-L4"
    historical.mkdir(parents=True)
    write_json(historical / "ladder.json", {"targets": points.TARGETS})
    old = {f"target_{i}_{f}": value for i, t in enumerate(points.TARGETS)
           for f, value in states["L4"][t].items()}
    monkeypatch.setattr(points, "stage0_available", lambda *_: [])
    monkeypatch.setattr(points, "load_archive", lambda _: old)
    monkeypatch.setattr(points, "load_levels", lambda _: states)
    monkeypatch.setattr(points, "snapshots", lambda _: {t: {"time": t, "path": None} for t in points.TARGETS})
    monkeypatch.setattr(points, "snapshot_state", lambda _: states["L8"][0.25])
    monkeypatch.setattr(points, "make_problem", lambda _: None)
    monkeypatch.setattr(points, "split", lambda _: (None, None))
    monkeypatch.setattr(points, "kernels", lambda *_: (None, None))
    monkeypatch.setattr(points, "aligned", lambda *_: dict.fromkeys(points.FIELDS, 1.0))
    from benchmarks import pc_c1_stage1_wave as wave

    monkeypatch.setattr(wave, "reference", lambda *_: reference)
    plan = tmp_path / "plan.json"
    write_json(plan, {"reference_jobs": [job]})
    output = tmp_path / "output"
    assert main(["precheck", str(plan), str(tmp_path), str(output), "study", "--stage0", str(tmp_path)]) == 0
    roundtrip = read_json(output / "partial.json")["result"]
    assert roundtrip["status"] == "complete"
    assert roundtrip["levels"] == {job["id"]: metadata}
    assert len(roundtrip["rows"]) == 8
    assert all(len(row["B_runs"]) == 24 for row in roundtrip["rows"])
