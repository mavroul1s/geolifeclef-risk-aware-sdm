import hashlib
import json

import numpy as np
import torch

from build_geolifeclef_distillation_job import CONFIG, source_code
from run_geolifeclef_distillation_source import (
    distillation_loss, normalize_environment, teacher_partitions,
)


def test_teacher_soft_targets_only_use_other_geographic_blocks():
    blocks = np.array(["a", "a", "b", "b", "c", "d", "e", "b"])
    folds = teacher_partitions(blocks, 2)
    assert set(folds) == {0, 1}
    for fold in (0, 1):
        assert set(blocks[folds == fold]).isdisjoint(blocks[folds != fold])
    perm = np.array([5, 1, 0, 3, 2, 4, 7, 6])
    np.testing.assert_array_equal(teacher_partitions(blocks[perm], 2), folds[perm])


def test_environment_statistics_use_only_teacher_fitting_rows():
    env = np.array([[1.0, np.nan], [3.0, 0.25], [51.0, 7.0]])
    edited = env.copy()
    edited[2] = [-100.0, np.nan]
    base = normalize_environment(env, [0, 1])
    np.testing.assert_array_equal(base[:2], normalize_environment(edited, [0, 1])[:2])
    np.testing.assert_array_equal(base[0], [-1, 0, 0, 1])
    assert np.isfinite(base).all()


def test_multilabel_distillation_masks_unsupported_species():
    student = torch.tensor([[0., -.5, .8]], requires_grad=True)
    teacher = torch.tensor([[3., 20., 2.]])
    observed = torch.tensor([[True, False, True]])
    loss = distillation_loss(student, teacher, observed, 2.0)
    other = teacher.clone()
    other[0, 1] = -20.
    assert torch.equal(loss, distillation_loss(student, other, observed, 2.0))
    loss.backward()
    assert student.grad[0, 1] == 0
    assert student.grad[0, 0] < 0 and student.grad[0, 2] < 0


def test_generated_kaggle_source_loads_shared_standalone_definitions():
    torch.set_num_threads(1)
    policy = CONFIG.read_bytes()
    code = source_code(json.loads(policy), hashlib.sha256(policy).hexdigest())
    definitions, entry = code.rstrip().rsplit("\n", 1)
    assert entry.startswith("source_run(")
    scope = {}
    exec(compile(definitions, "standalone_source.ipynb", "exec"), scope)
    with torch.inference_mode():
        x = torch.zeros(2, 6, 64, 64)
        teacher = scope["ClimateSoilTeacher"](4, 7).eval()
        assert teacher(x, torch.zeros(2, 4)).shape == (2, 7)
        assert not torch.equal(teacher(x, torch.zeros(2, 4)), teacher(x, torch.ones(2, 4)))
        assert scope["make_model"](7).eval()(x).shape == (2, 7)


def test_field_budget_never_uses_outer_fold_outcomes_for_vocabulary_or_top_k():
    from run_geolifeclef_distillation_field import field_plans

    group = np.repeat(np.arange(8), 2)
    fold = group % 2
    truth = np.ones((len(group), 4), dtype=bool)
    field = {"folds": 2, "subset_seed": 17}
    policy = {"inventory": {"minimum_adaptation_plot_occurrences_per_class": 3,
                            "minimum_adaptation_groups_per_class": 2}}
    chosen = field_plans(truth, fold, group, field, policy)
    changed = truth.copy()
    changed[fold == 0, 0] = False
    replay = field_plans(changed, fold, group, field, policy)
    for budget in ("full", "half"):
        before, classes, k = chosen[0][1][budget]
        after, other_classes, other_k = replay[0][1][budget]
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(classes, other_classes)
        assert k == other_k
        assert set(group[before]).isdisjoint(group[chosen[0][0]])
    assert len(chosen[0][1]["half"][0]) == len(chosen[0][1]["full"][0]) // 2


def test_generated_field_notebook_has_required_standalone_definition_bindings():
    from build_geolifeclef_distillation_job import field_code

    code = field_code(json.loads(CONFIG.read_text()), "config", "inputs", "checkpoint", "policy")
    definitions, entry = code.rstrip().rsplit("\n", 1)
    assert entry.startswith("field_run(")
    scope = {}
    exec(compile(definitions, "standalone_field.ipynb", "exec"), scope)
    assert scope["field_array_metadata"](np.arange(48), np.arange(10), 3,
                                         {"batch_size": 16, "epochs": 4})["updates"] == 12
    assert scope["FIELD_ARMS"]["labels_full"] == scope["FIELD_ARMS"]["labels_half"]
