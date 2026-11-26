import numpy as np


def _weighted_solve(design, prior, weights, response):
    weighted_design = design * weights[:, None]
    return np.linalg.solve(design.T @ weighted_design + prior, weighted_design.T @ response)


def _constraint_set(design, active, floors):
    """同一量测行只保留最高的已耗时下界；否则同一行不同下界互相矛盾。"""
    if not active.any():
        return np.zeros((0, design.shape[1])), np.zeros(0)
    rows = design[active]
    values = floors[active]
    grouped = {}
    for row, value in zip(rows, values, strict=True):
        signature = tuple(row)
        grouped[signature] = max(value, grouped.get(signature, value))
    constraints = np.asarray(list(grouped.keys()), dtype=float)
    return constraints, np.asarray(list(grouped.values()), dtype=float)


def _constrained_solve(design, prior, weights, response, active, floors):
    """已完工实绩做加权最小二乘，同时把仍过短的留架单已耗时作为下界。"""
    weighted_design = design * weights[:, None]
    normal = design.T @ weighted_design + prior
    right = weighted_design.T @ response
    constraints, values = _constraint_set(design, active, floors)
    if not len(values):
        return np.linalg.solve(normal, right)
    size = normal.shape[0]
    count = constraints.shape[0]
    kkt = np.zeros((size + count, size + count))
    kkt[:size, :size] = normal
    kkt[:size, size:] = constraints.T
    kkt[size:, :size] = constraints
    bounds = np.concatenate((right, values))
    solution, *_ = np.linalg.lstsq(kkt, bounds, rcond=None)
    return solution[:size]


def _robust(design, prior, response, mask, scale):
    """在已完工实绩上做双侧 Huber 回归，截尾下界不参与。"""
    coefficients = _weighted_solve(design, prior, mask.astype(float), response)
    weight = mask.astype(float)
    for _ in range(24):
        errors = response - design @ coefficients
        robust = np.minimum(1, 1.4 * scale / np.maximum(1e-9, np.abs(errors)))
        weight = np.where(mask, robust, 0.0)
        proposal = _weighted_solve(design, prior, weight, response)
        if np.max(np.abs(proposal - coefficients)) < 1e-7:
            coefficients = proposal
            break
        coefficients = proposal
    return coefficients, weight


def fit_kernel(rows):
    matrix = np.asarray([sample.values for sample in rows], dtype=float)
    response = np.asarray([sample.outcome for sample in rows], dtype=float)
    # 留架单只记录封班时的已耗时，是完工时长的右截尾下界，不能当作完工实绩。
    censored = np.asarray([not sample.observed for sample in rows], dtype=bool)
    finished = ~censored
    if not finished.any():
        raise ValueError('拟合至少需要一条已完工实绩')
    design = np.column_stack((np.ones(len(matrix)), matrix))
    prior = np.eye(design.shape[1]) * .6
    prior[0, 0] = 0

    # 只用已完工实绩拟合，并用它估计残差尺度。
    base, weight = _robust(design, prior, response, finished, .7)
    residuals = response - design @ base
    scale = max(.7, 1.4826 * float(np.median(np.abs(residuals[finished]))))
    base, weight = _robust(design, prior, response, finished, scale)

    # 只有估时短于已耗时的留架单才构成下界约束；估时已经更长的留架单不参与，
    # 更长的估时不会因此被压低。约束集只增不减，避免来回振荡。
    constrained_set = censored & (response - design @ base > 1e-9)
    coefficients = base
    for _ in range(24):
        # 已完工实绩做加权最小二乘；留架单只以等号下界进入，不产生向下拉力。
        proposal = _constrained_solve(design, prior, weight, response, constrained_set, response)
        settled = np.max(np.abs(proposal - coefficients)) < 1e-7
        coefficients = proposal
        # 任何仍未满足下界的留架单都纳入约束集，保证不出现估时短于已耗时。
        violated = censored & (response - design @ coefficients > 1e-7)
        if settled and not (violated & ~constrained_set).any():
            break
        constrained_set = constrained_set | violated
    constrained = int(constrained_set.sum())
    downweighted = finished & (np.abs(response - design @ base) > 1.4 * scale)
    return tuple(map(float, coefficients)), (('残差尺度', scale), ('降权波次', int(downweighted.sum())),
                                            ('留架单', int(censored.sum())),
                                            ('留架约束', constrained))


def score_kernel(weights, sample):
    contributions = tuple(value * beta for value, beta in zip(sample.values, weights[1:], strict=True))
    score = max(0.0, weights[0] + sum(contributions))
    return score, contributions
