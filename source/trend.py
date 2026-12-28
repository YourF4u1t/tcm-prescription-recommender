"""Estimate within-symptom changes over ordered training records."""
import numpy as np


def spline_basis(age, knot):
    return np.column_stack((age, np.maximum(age - knot, 0.)))


def recent_segment_shift(fit, query, training, symptoms, herbs, base, config):
    """Recompute the two-column within-symptom spline using released fitting rows."""
    age = np.asarray(fit.ids, dtype=np.float64)
    age = 2 * (age - age[0]) / (age[-1] - age[0]) - 1
    exposures = spline_basis(age, config['knot'])
    labels = [sorted(training[uid]) for uid in fit.ids]
    lengths = np.asarray(list(map(len, labels)))
    owner = np.repeat(np.arange(len(lengths)), lengths)
    items = np.concatenate(labels)
    per_hit = 2 / (5 + lengths[owner])
    mass = per_hit.sum() / len(lengths)

    groups = len(fit.combos)
    counts = np.bincount(fit.inverse)
    centers = np.stack([np.bincount(fit.inverse, weights=col) / counts for col in exposures.T], axis=1)
    delta = exposures - centers[fit.inverse]
    info = np.zeros((groups, 2, 2))
    rhs = np.zeros((groups, 2, herbs))
    for i in range(2):
        weighted_hits = np.bincount(fit.inverse[owner] * herbs + items,
                                    weights=delta[owner, i] * per_hit, minlength=groups * herbs)
        rhs[:, i] = weighted_hits.reshape(groups, herbs)
        for j in range(2):
            info[:, i, j] = np.bincount(fit.inverse, weights=delta[:, i] * delta[:, j], minlength=groups)
    coeff = np.linalg.solve(info.sum(0) + np.diag(config['global_precision']), rhs.sum(0))
    info_sym = np.zeros((symptoms, 2, 2))
    rhs_sym = np.zeros((symptoms, 2, herbs))
    for index, combo in enumerate(fit.combos):
        info_sym[list(combo)] += info[index] / len(combo)
        rhs_sym[list(combo)] += rhs[index] / len(combo)
    precision = np.diag(config['symptom_precision'])
    local = np.linalg.solve(info_sym + precision, rhs_sym + precision @ coeff)
    lookup = dict(zip(fit.combos, centers, strict=True))
    fallback = exposures.mean(axis=0)
    context = np.stack([lookup.get(combo, fallback) for combo in query.combos])
    effects = np.stack([local[list(combo)].mean(axis=0) if combo else coeff for combo in query.combos])
    distance = spline_basis(np.asarray([config['position']]), config['knot']) - context
    shift = np.einsum('ri,rih->rh', distance, effects)
    correction = np.maximum(base + config['strength'] * shift / mass, 0)
    return correction - base
