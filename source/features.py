"""Encode symptom IDs and pooled name vectors."""
import numpy as np
import torch
from torch.nn import functional as F


def set_features(sets, names):
    indicators = np.zeros((len(sets), len(names)), dtype=np.float32)
    for row, tokens in enumerate(sets):
        indicators[row, list(tokens)] = 1
    binary = torch.from_numpy(indicators)
    semantic = F.normalize(binary @ F.normalize(names, dim=1), dim=1)
    return torch.cat((F.normalize(binary, dim=1), semantic), dim=1)
