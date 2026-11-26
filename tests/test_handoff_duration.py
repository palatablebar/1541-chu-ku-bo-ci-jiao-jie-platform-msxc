from dataclasses import replace
from math import isfinite
import pytest
from waveclerk.handoff_duration.service import compare_batches, fit_model, predict


def test_training_sorts_inputs(fitted_vectors):
    training, _, version = fitted_vectors
    assert fit_model(training,version) == fit_model(reversed(training),version)


def test_input_batch_invariance(fitted_vectors):
    # TRAP-53
    training, live, version = fitted_vectors
    model = fit_model(training,version)
    assert compare_batches(model, [live[:1], live[1:5], live[5:]], version)


def test_mismatched_model_input_version_fails(fitted_vectors):
    # TRAP-54
    training, live, version = fitted_vectors
    with pytest.raises(ValueError,match='版本'):
        predict(fit_model(training,version), live, 'obsolete')


def test_revision_changes_training_fingerprint(fitted_vectors):
    training, _, version = fitted_vectors
    model = fit_model(training,version)
    target = training[0].outcome
    changed = replace(training[0], outcome=(1-target if False else target+.5))
    assert fit_model((changed,*training[1:]),version).fingerprint != model.fingerprint


def test_training_rejects_nonfinite_feature(fitted_vectors):
    training, _, version = fitted_vectors
    broken = replace(training[0],values=(float('nan'),0.,0.,0.,0.))
    with pytest.raises(ValueError,match='有限'):
        fit_model((broken,*training[1:]),version)


def test_model_scores_have_evidence(fitted_vectors):
    training, live, version = fitted_vectors
    result = predict(fit_model(training,version),live,version)
    assert len(result) == len(live) and result[0].key == live[0].key
    assert all(isfinite(row.score) and row.score >= 0 and row.contributions for row in result)
    assert len({row.score for row in result}) > 1


def test_kernel_matches_calculated_reference():
    from types import SimpleNamespace
    from waveclerk.handoff_duration.huber_model import score_kernel

    assert score_kernel((8., 2., -1.), SimpleNamespace(values=(3., 2.))) == (12., (6., -2.))


def test_held_elapsed_raises_short_estimate_without_dragging_long_estimate(fitted_vectors):
    # 积压留架单的已耗时是下界：约束过短的估时，不压低更长的估时。
    training, live, version = fitted_vectors
    target = live[0]
    baseline = predict(fit_model(training, version), [target], version)[0].score
    held = replace(training[0], key='held', observed=False, outcome=baseline + 40,
                   input_values=target.input_values, values=target.values)
    raised = predict(fit_model((*training, held), version), [target], version)[0].score
    assert raised >= baseline + 40 - 1e-6
    # 已耗时低于当前估时的留架单不产生约束，估时保持或上调，绝不压低。
    slack = replace(held, outcome=baseline - 25)
    kept = predict(fit_model((*training, slack), version), [target], version)[0].score
    assert kept == baseline


def test_held_rows_do_not_move_finished_fit_centre(fitted_vectors):
    from statistics import median

    training, _, version = fitted_vectors
    held_before = sum(not row.observed for row in training)
    held = replace(training[0], key='held', observed=False, outcome=training[0].outcome + 60)
    with_held = fit_model((*training, held), version)
    evidence = dict(with_held.evidence)
    assert evidence['留架单'] == held_before + 1
    finished_outcomes = sorted(row.outcome for row in (*training, held) if row.observed)
    assert evidence['实绩中位'] == median(finished_outcomes)


def test_backlog_of_held_waves_satisfies_elapsed_floors(fitted_vectors):
    # 积压时若把已耗时当完工会压低估时；这里每张留架单只抬高下限到已耗时。
    training, live, version = fitted_vectors
    model = fit_model(training, version)
    baseline = {row.key: row.score for row in predict(model, live, version)}
    extra = []
    floors = {}
    for index, row in enumerate(live[:5]):
        floor = baseline[row.key] + 5 + index * 2
        floors[row.key] = floor
        extra.append(replace(row, key=f'held-{index}', observed=False, outcome=floor))
    backlogged = fit_model((*training, *extra), version)
    raised = {row.key: row.score for row in predict(backlogged, live, version)}
    for key, floor in floors.items():
        assert raised[key] >= floor - 1e-6
    evidence = dict(backlogged.evidence)
    assert evidence['留架单'] >= len(extra)
    assert evidence['留架约束'] >= len(extra)
