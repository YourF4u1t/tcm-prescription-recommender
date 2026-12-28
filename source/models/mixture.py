"""A shared symptom encoder with gated prescription modes."""
import numpy as np
import torch
from torch import nn


class RecipeLikelihood(nn.Module):
    def __init__(self, width, count, items, observed=None):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(width, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.12),
                                      nn.Linear(160, 112), nn.GELU())
        self.presence = nn.Linear(112, items)
        self.offsets = nn.Parameter(torch.zeros(count, items))
        self.gate = nn.Linear(112, count)
        if observed is None:
            return
        with torch.no_grad():
            marginal = observed.mean(0)
            self.presence.bias.copy_(marginal.clamp(5e-5, .7).logit())
            if count > 1:
                self.offsets.copy_(.3 * torch.randn_like(self.offsets))
                self.offsets.add_(observed[torch.arange(count) * (len(observed)//count)] * 1.2)

    def forward(self, values):
        feature = self.features(values)
        base = self.presence(feature)
        # Center the offsets to disentangle them from the shared output bias.
        offset = self.offsets - self.offsets.mean(dim=0, keepdim=True)
        return base[:, None] + offset, self.gate(feature).log_softmax(dim=1)


@torch.inference_mode()
def predict(model, inputs, batch_size):
    model.eval()
    result = []
    for batch in inputs.split(batch_size):
        logits, gate = model(batch)
        result.append((logits.sigmoid() * gate.exp()[:, :, None]).sum(1).numpy())
    return np.concatenate(result)


def mixture_scores(inputs, checkpoint, herbs, components):
    model = RecipeLikelihood(inputs.shape[1], components, herbs)
    with np.load(checkpoint, allow_pickle=False) as arrays:
        model.load_state_dict({key: torch.from_numpy(arrays[key]) for key in arrays.files})
    return predict(model, inputs, batch_size=80)
