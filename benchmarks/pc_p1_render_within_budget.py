"""Render v1's common within-budget flag from the unchanged solver measurements."""
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from shutil import copyfile

root = Path(__file__).parent
raw, output = root / "results-v1", root / "registered-results-v1"
doc = json.loads((raw / "levers.json").read_text())
assert not doc["time_cap_reached"]
assert len(doc["systems"]) == 105

counts = Counter()
changed = Counter()
for system in doc["systems"]:
    assert len(system["solves"]) == 21
    for row in system["solves"]:
        within = row["converged"] and row["arnoldi_products"] <= 50
        group = row["preconditioner"], row["solver"], row["operator"], system["cohort"]
        if row["within_budget"] != within:
            assert row["solver"] == "SU" and row["within_budget"] and not within
            changed[group] += 1
        row["within_budget"] = within
        counts[group] += within
for row in doc["combination_summary"]:
    group = tuple(row[name] for name in ("preconditioner", "solver", "operator", "cohort"))
    assert row["within_budget"] - counts[group] == changed[group]
    row["within_budget"] = counts[group]
doc["provenance"]["within_budget_rendering"] = {
    "rule": "converged and arnoldi_products <= 50, including SU diagnostics",
    "solver_cap_for_SU": 400,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}

output.mkdir(exist_ok=True)
(output / "levers.json").write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
with gzip.open(raw / "levers_solves.csv.gz", "rt", encoding="utf-8", newline="") as src:
    reader = csv.DictReader(src)
    fields = reader.fieldnames
    rows = list(reader)
assert len(rows) == 105 * 21
for row in rows:
    within = row["converged"] == "True" and int(row["arnoldi_products"]) <= 50
    if row["within_budget"] != str(within):
        assert row["solver"] == "SU"
        row["within_budget"] = str(within)
with (output / "levers_solves.csv.gz").open("wb") as fd:
    with gzip.GzipFile(filename="", fileobj=fd, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, newline="", encoding="utf-8") as text:
            writer = csv.DictWriter(text, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
for name in ("levers_ritz.npz", "population_h.json"):
    copyfile(raw / name, output / name)
print("SU rows above the comparative 50-product budget", sum(changed.values()))
print("Counts by stratum", dict(sorted(changed.items())))
