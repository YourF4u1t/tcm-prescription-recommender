"""Rank herbs using environment, recipe, trend and first-herb signals."""
import numpy as np

from .attribution import fit_expert, normal
from .models.decoder import first_probabilities
from .models.environment import marginal_scores
from .models.mixture import mixture_scores
from .trend import recent_segment_shift


def normalize_channels(values):
    """Normalize across herbs, keeping each expert on its own scale."""
    positive = np.maximum(values.transpose(0, 2, 1), 0)
    totals = np.maximum(positive.sum(axis=-1, keepdims=True), 1e-15)
    return (positive / totals).transpose(0, 2, 1)


def rank_vote(mass, curve, settings):
    """Interpolate the model probabilities with a calibrated vote for each rank."""
    order = np.argsort(-mass, axis=1, kind='stable')
    positions = np.argsort(order, axis=1, kind='stable')
    limit = settings['limit']
    weights = np.maximum(curve[:limit] - curve[limit - 1], 0.)
    weights /= max(1e-10, weights.sum())
    vote = np.where(positions < limit, weights[np.minimum(positions, limit - 1)], 0.)
    share = settings['share']
    return (1 - share) * mass + share * vote.astype(np.float32)


def load_aligned(path, field, fit, query):
    with np.load(path, allow_pickle=False) as inputs:
        for key, values in [('fit_ids', fit.ids), ('user_ids', query.ids), ('inverse', query.inverse)]:
            if not np.array_equal(inputs[key], values):
                raise ValueError(f'Row alignment mismatch in {path.name}: {key}')
        return inputs[field]


def rank_herbs(models, fit, query, training, inputs, symptoms, config):
    prior = load_aligned(models / 'prior.npz', 'scores', fit, query)
    herbs = prior.shape[1]
    env = config['environment']
    expert = marginal_scores(inputs, herbs, models / 'environment.pt', env)
    share = env['share']
    base = ((1 - share) * normalize_channels(prior[..., None])[..., 0]
            + share * normalize_channels(expert[..., None])[..., 0])

    def probabilities(member):
        return mixture_scores(inputs, models / member['checkpoint'], herbs, member['components'])

    panel = np.stack([probabilities(m) for m in config['mixtures']], axis=2)
    masses = normalize_channels(panel).astype(np.float32)
    settings = config['rank_curve']
    with np.load(models / 'curves.npz', allow_pickle=False) as archive:
        # The global calibration is shared across support groups.
        curves = archive[settings['style']][0]
    votes = [rank_vote(masses[:, :, i], curve, settings) for i, curve in enumerate(curves)]
    shift = recent_segment_shift(fit, query, training, symptoms, herbs, base, config['spline'])
    channels = np.stack([base, *votes, shift], axis=2).astype(np.float32)
    weights = np.asarray(config['weights'], dtype=np.float32)
    scores = np.maximum(channels @ weights, 0)

    # Two members interpolate their vote with a second checkpoint.
    changes = []
    for pair in config['paired_models']:
        i = pair['index']
        mass = normalize_channels(probabilities(pair)[:, :, None])[:, :, 0]
        alternative = rank_vote(mass, curves[i], settings)
        changes.append(config['weights'][i + 1] * pair['fraction'] * (alternative - votes[i]))
    return np.maximum(scores + sum(changes), 0.)


def build_base(models, fit, query, training, inputs, names, config):
    anchor = rank_herbs(models, fit, query, training, inputs, len(names), config['ranking'])
    first = config['first_herb']
    probs = first_probabilities(inputs, models / 'chain_epoch10.npz', anchor.shape[1], first['batch_size'])
    support = dict(zip(fit.combos, np.bincount(fit.inverse), strict=True))
    sparse = np.asarray([support.get(group, 0) < first['support_threshold'] for group in query.combos])
    original = normalize_channels(anchor[..., None])[..., 0]
    initial = normalize_channels(probs[..., None])[..., 0]
    low, high = [(1 - w) * original + w * initial for w in first['shares']]
    combined = np.where(sparse[:, None], low, high)

    # Apply the attribution correction only to records with multiple symptoms.
    setting = config['attribution']
    expert = fit_expert(fit, query, training, names.numpy(), anchor, setting)
    share = setting['overlay']
    adjusted = (1 - share) * anchor + share * expert * anchor.sum(axis=1, keepdims=True)
    mask = np.asarray([len(group) >= setting['min_symptoms'] for group in query.combos])
    combined[mask] += normal(adjusted[mask]) - normal(anchor)[mask]
    return combined
