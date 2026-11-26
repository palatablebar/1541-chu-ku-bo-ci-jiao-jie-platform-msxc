from dataclasses import replace
import pytest
from waveclerk.completion_bands.service import check_point, prepare_verification, performance, ranked_error, boundary_diagnostics


def test_no_outcome_gets_undefined_metrics(prediction):
    # TRAP-43
    row = replace(prediction,outcome=None)
    stats = performance([check_point(row,prepare_verification([]))])
    assert (stats.status,stats.count,stats.mae,stats.error) == ('NO_MATURE_RESULT',0,None,None)


def test_empty_calibration_requires_review(prediction):
    # TRAP-44
    checked = check_point(prediction,prepare_verification([]))
    assert checked.uncertain and checked.upper is None


def test_conformal_finite_sample_quantile_is_conservative():
    assert ranked_error([1,2,3,4,5],.8) == 5
    assert ranked_error([1,2,3,4,5],.4) == 3
    with pytest.raises(ValueError,match='比例'):
        ranked_error([1],1)


def test_interval_stretches_toward_observed_misses(prediction):
    source = replace(prediction,score=8.,outcome=12.,observed=True)
    checked = check_point(source,prepare_verification([source]))
    assert checked.lower == 8. and checked.upper == 12.


def test_censored_target_does_not_fit_error_band(prediction):
    point = replace(prediction,observed=False,outcome=0.)
    assert prepare_verification([point]).size == 0


def test_interval_is_exact_when_residual_vanishes(prediction):
    anchor = replace(prediction,outcome=prediction.score,observed=True)
    check = check_point(anchor,prepare_verification([anchor],coverage=.8))
    assert check.lower == check.upper == check.estimate


def test_cutoff_slices_separate_underrun_and_overrun(prediction):
    checks = [check_point(replace(prediction,score=score,outcome=outcome,observed=True),prepare_verification([]))
              for score,outcome in [(2.0,4.0),(3.0,2.0),(4.0,4.0)]]
    stats = boundary_diagnostics(checks,3)
    assert (stats['实绩超线'],stats['估计超线'],stats['额外复测'],stats['漏查']) == (2,2,1,1)


def _held(prediction, elapsed, slack_min=40.):
    raw = replace(prediction, observed=False, outcome=elapsed, input_values=(*prediction.input_values[:5], slack_min))
    return check_point(raw, prepare_verification([]))


def test_held_replay_marks_late_at_loading_buffer_line(prediction):
    from waveclerk.completion_bands.service import held_replay, held_verdict

    # 留架单已耗时达到本单装车缓冲线即记迟到，否则待定。
    late = _held(prediction, elapsed=40., slack_min=46.)
    pending = _held(prediction, elapsed=39.999, slack_min=46.)
    assert held_verdict(late) == '迟到' and held_verdict(pending) == '待定'
    rows = held_replay([late, pending])
    assert [row['回放判定'] for row in rows] == ['迟到', '待定']
    assert all(row['是否计入平均误差'] is False for row in rows)


def test_held_replay_never_counts_in_mean_error(prediction):
    # 把已耗时当完工会压低估时误差，所以留架单只报判定，不进平均误差。
    finished = check_point(replace(prediction, score=8., outcome=12., observed=True), prepare_verification([]))
    held = _held(prediction, elapsed=45.)
    report = performance([finished, held])
    assert report.count == 1 and report.mae == 4.
    assert (report.held_late, report.held_pending, report.held_total()) == (1, 0, 1)


def test_calibration_band_ignores_held_elapsed_as_result(prediction):
    # 校准区间只认已完工实绩，留架单的已耗时不能撑开区间。
    held = replace(prediction, observed=False, outcome=prediction.score + 50.)
    assert prepare_verification([held]).size == 0
