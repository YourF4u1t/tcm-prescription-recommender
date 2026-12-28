"""Average conditional predictions over training record segments."""
import torch
from torch import nn


class SharedUtility(nn.Module):
    """Shared symptom representation and herb logits."""

    def __init__(self, inputs, herbs):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(inputs, 192), nn.LayerNorm(192), nn.GELU(),
                                  nn.Dropout(.12), nn.Linear(192, 128), nn.GELU())
        self.utility = nn.Linear(128, herbs)


class EnvironmentNet(nn.Module):
    """Learn a low-rank adjustment for each segment."""

    def __init__(self, inputs, herbs, blocks, latent):
        super().__init__()
        self.model = SharedUtility(inputs, herbs)
        self.register_buffer('prior', torch.zeros(blocks))
        self.env = nn.Parameter(torch.empty(blocks, latent))
        self.mobility = nn.Linear(128, latent, bias=False)
        self.loading = nn.Linear(latent, herbs, bias=False)

    def forward(self, symptoms):
        hidden = self.model.stem(symptoms)
        base = self.model.utility(hidden)
        centered = self.env - self.prior @ self.env
        modulation = 1 + .5 * torch.tanh(self.mobility(hidden))
        effect = self.loading(modulation[:, None] * centered[None])
        conditional = base[:, None] + effect
        return (conditional.sigmoid() * self.prior[None, :, None]).sum(dim=1)


@torch.inference_mode()
def marginal_scores(inputs, herbs, checkpoint, config):
    model = EnvironmentNet(inputs.shape[1], herbs, config['environment_blocks'], config['environment_rank'])
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    model.eval()
    if model.prior.tolist() != config['fixed_block_prior']:
        raise ValueError('Checkpoint environment weights differ from the frozen prior')
    return torch.cat([model(part) for part in inputs.split(128)]).numpy()
