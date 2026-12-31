"""Checks of the common-species pairing and frozen private notebook."""

import ast
import json

import numpy as np
import pytest
from build_geolifeclef_area_common import CONFIG, NB, PROTOCOL, REF, file_digest, program
from run_geolifeclef_area_common import common_design, common_schedule, shared_tasks


def example():
    test = np.arange(10, 12)
    tasks = {}
    for arm, n, core in [("wide", 8, [0, 1, 2, 4, 5]), ("dense", 4, [1, 3, 4, 5])]:
        y = np.zeros((n, 6), bool)
        y[:3, core] = True
        y[3:, 0 if n == 8 else 3] = True
        tasks["study_" + arm] = (2, (np.arange(n), test, y, np.array(core), np.full(n, 3), arm))
    return tasks


def test_intersection_matches_by_id_and_preserves_rows():
    original = example()
    paired = shared_tasks(dict(reversed(list(original.items()))))
    for key, (k, data) in paired.items():
        assert k == 2
        np.testing.assert_array_equal(data[3], [1, 4, 5])
        for i in [0, 1, 2, 4, 5]:
            assert data[i] is original[key][1][i]
        assert not data[2][-1, data[3]].any()
    assert len(original["study_wide"][1][3]) == 5
    assert common_design(paired) != common_design(original)
    assert common_design(shared_tasks(original)) == common_design(paired)


@pytest.mark.parametrize(
    "bad",
    ["missing", "other", "wrong_k", "small", "columns", "ordering", "test", "leak", "support"],
)
def test_reject_invalid_pair(bad):
    tasks = example()
    data = list(tasks["study_dense"][1])
    if bad == "missing":
        tasks.pop("study_wide")
    if bad == "other":
        tasks["study_third"] = tasks["study_dense"]
    if bad == "small":
        data[3] = np.array([3, 5])
    if bad == "columns":
        data[2] = data[2][:, :-1]
    if bad == "ordering":
        data[3] = data[3][::-1]
    if bad == "test":
        data[1] = data[1][::-1]
    if bad == "leak":
        data[0][-1] = 10
    if bad == "support":
        data[2][1, 4] = False
    tasks["study_dense"] = (3 if bad == "wrong_k" else 2, tuple(data))
    with pytest.raises(ValueError):
        shared_tasks(tasks)


def test_published_code_matches_sources_and_protocol():
    notebook = json.loads(NB.read_text())
    (cell,) = notebook["cells"]
    code = "".join(cell["source"])
    plan = ast.literal_eval(ast.parse(code).body[-1].value.args[0])
    config = json.loads(CONFIG.read_text())
    assert code == program(plan) and cell["outputs"] == []
    assert all(plan[k] == v for k, v in config.items())
    assert plan["config_sha256"] == file_digest(CONFIG)
    assert plan["protocol_sha256"] == file_digest(PROTOCOL)
    assert plan["analysis_5b_sha256"] == file_digest(REF)
    assert plan["seeds"] == json.loads(REF.read_text())["seeds"]
    assert plan["pairs"] == {"NEON": 100, "NWCA": 50}
    assert "torch.cuda.is_available()" in code and "common_run(" in code
    assert not any(key in code for key in ["KAGGLE_KEY", "api_token", "/home/", "kaggle.json"])


def test_paired_schedule_and_drift():
    plan = json.loads(CONFIG.read_text())
    tasks = {}
    for cohort, n in plan["pairs"].items():
        for i in range(n):
            for layout in ("wide", "dense"):
                core = np.arange(25 + plan["minimum_surplus"][cohort])
                tasks[f"{cohort}_{i}_{layout}"] = (25, (None, None, None, core, None, layout))
    plan["common_sha256"] = common_design(tasks)
    out = list(common_schedule(plan, tasks))
    assert len(out) == len({tag for tag, _, _ in out}) == 1500
    assert [s for _, s, _ in out[::300]] == plan["seeds"]
    with pytest.raises(ValueError):
        list(common_schedule({**plan, "seeds": [3] * 5}, tasks))
    tasks["NEON_1_dense"][1][3][-1] += 1
    with pytest.raises(ValueError, match="changed"):
        list(common_schedule(plan, tasks))
