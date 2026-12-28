"""Distribute per-herb utility among co-occurring symptoms."""
import numpy as np
from scipy.sparse import csr_matrix


def normal(matrix):
    return matrix / matrix.sum(axis=1, keepdims=True).clip(min=1e-8)


def incidence(combos, width):
    rows, columns = [], []
    for row, combo in enumerate(combos):
        rows.extend([row] * len(combo))
        columns.extend(combo)
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)), shape=(len(combos), width))


def gates(matrix):
    return matrix.multiply((1 / np.asarray(matrix.sum(axis=1)).ravel())[:, None]).tocsr()


def fit_expert(fit, query, training, symptom_vectors, anchor, setting):
    width = len(symptom_vectors)
    observations = incidence(fit.combos, width)
    issued_symptoms = incidence(query.combos, width)
    counts = np.bincount(fit.inverse).astype(np.float32)
    rows, columns, values = [], [], []
    for index, identity in enumerate(fit.ids):
        recipe = sorted(training[identity])
        rows.extend([index] * len(recipe))
        columns.extend(recipe)
        values.extend([2 / (5 + len(recipe))] * len(recipe))
    labels = csr_matrix((np.asarray(values, dtype=np.float32), (rows, columns)),
                        shape=(len(fit.ids), anchor.shape[1]))
    lookup = csr_matrix((np.ones(len(fit.ids), dtype=np.float32), (fit.inverse, np.arange(len(fit.ids)))),
                        shape=(len(fit.combos), len(fit.ids)))
    utility = (lookup @ labels).toarray()
    background = utility.sum(axis=0)
    expected_mass = float(background.sum() / len(fit.ids))
    background = background.clip(min=1e-7)
    background /= background.sum()
    marginal = observations.T @ utility
    marginal_count = np.asarray(observations.T @ counts).ravel()
    pooled = normal(marginal + 20. * expected_mass * background)

    embedding = np.array(symptom_vectors, dtype=np.float32, copy=True)
    embedding /= np.linalg.norm(embedding, axis=1, keepdims=True).clip(min=1e-8)
    similarities = np.maximum(embedding @ embedding.T - .62, 0.) ** 3
    np.fill_diagonal(similarities, 0.)
    similarity = normal(similarities * np.sqrt(marginal_count))
    neighbor = (similarity @ pooled) + 1e-6 * background
    shrunk_profiles = .25 * background + .75 * normal(neighbor)

    prior = setting['pseudo_cases'] * expected_mass * shrunk_profiles
    estimate = normal(marginal + prior)
    background_share = setting['background']
    mixing = ((1 - background_share) * gates(observations)).tocsr()
    fixed = background_share * background
    for _ in range(setting['steps']):
        mixture = (mixing @ estimate) + fixed
        attributed = (mixing.T @ (utility / mixture.clip(min=1e-8))) * estimate
        estimate = normal(attributed + prior)
    expert = normal((1 - background_share) * (gates(issued_symptoms) @ estimate) + fixed)
    return expert
