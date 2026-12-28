"""Fit and aggregate the prescription-group ensemble."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models.mixture import RecipeLikelihood, predict


def retrain(arrays, member, epochs, offset):
    inverse, features, labels = arrays
    seed = member['seed']
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RecipeLikelihood(features.shape[1], member['components'], labels.shape[1], observed=labels)

    packed = np.packbits(labels.numpy() > 0, axis=1)
    _, groups = np.unique(packed, axis=0, return_inverse=True)
    draws = np.random.default_rng(seed + offset).exponential(size=int(groups.max()) + 1)
    values = draws[groups]
    values /= values.mean()
    weights = torch.tensor(values, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.012)
    for _ in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(labels)), (len(labels) + 255) // 256):
            logits, gate = model(features[inverse[ids]])
            recipe = (logits * labels[ids, None]).sum(-1) - F.softplus(logits).sum(-1)
            likelihood = torch.logsumexp(gate + recipe, dim=1)
            loss = -(likelihood * weights[ids]).mean() + .003 * model.offsets.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
    return model, weights


def normalize(scores):
    positive = np.maximum(scores, 0.).astype(np.float32)
    return positive / np.maximum(positive.sum(axis=1, keepdims=True), 1e-12)


def aggregate(inputs, herbs, directory, config, training_arrays=None):
    total = np.zeros((len(inputs), herbs), dtype=np.float64)
    for number, member in enumerate(config['members'], start=1):
        path = directory / f'member{number:02d}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        if training_arrays is None:
            model = RecipeLikelihood(inputs.shape[1], member['components'], herbs)
            model.load_state_dict(state)
        else:
            model, _ = retrain(training_arrays, member, config['epochs'], config['sampling_seed_offset'])
            trained = model.state_dict()
            if any(not torch.equal(trained[key], value) for key, value in state.items()):
                raise ValueError(f'Member state mismatch: {number}')
        total += normalize(predict(model, inputs, batch_size=128))
    return (total / len(config['members'])).astype(np.float32)
