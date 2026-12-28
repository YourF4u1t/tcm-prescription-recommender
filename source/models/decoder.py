"""First-step prediction for prescriptions in random order."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class RandomOrder(nn.Module):
    def __init__(self, size, prior):
        super().__init__()
        self.symptoms = nn.Sequential(nn.Linear(size, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.13),
                                      nn.Linear(160, 112))
        self.herbs = nn.Embedding(prior.numel(), 64)
        self.history = nn.Linear(64, 112, bias=False)
        self.position = nn.Linear(2, 112, bias=False)
        self.output = nn.Linear(112, prior.numel() + 1)
        with torch.no_grad():
            self.output.bias[:-1].copy_(prior.clamp_min(1e-6).log())
            self.output.bias[-1] = -.8

    def forward(self, context, prefix_sum, prefix_size):
        step = prefix_size.float()
        position = torch.stack((step / 10., step.log1p()), dim=-1)
        history = self.history(prefix_sum / (1 + step.sqrt()).unsqueeze(-1))
        return self.output(F.gelu(context + history + self.position(position)))


@torch.inference_mode()
def first_probabilities(features, checkpoint, herbs, batch_size):
    model = RandomOrder(features.shape[1], torch.ones(herbs))
    with np.load(checkpoint, allow_pickle=False) as state:
        model.load_state_dict({name: torch.from_numpy(state[name]) for name in state.files})
    model.eval()
    probabilities = []
    for batch in features.split(batch_size):
        zeros = torch.zeros(len(batch), dtype=torch.long)
        context = model.symptoms(batch)
        history = torch.zeros((len(batch), model.herbs.embedding_dim))
        logits = model(context, history, zeros)[:, :herbs]
        probabilities.append(logits.softmax(dim=1).numpy())
    return np.concatenate(probabilities)
