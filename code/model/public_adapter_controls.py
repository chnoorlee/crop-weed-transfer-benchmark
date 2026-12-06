"""Ordinary residual MLP controls for the public-data SAM teacher study."""

import torch
from torch import nn

from .faa import FieldAwareAdapter
from .public_distillation import preserve_random_state


class ResidualMLPAdapter(nn.Module):
    """Token-wise residual bottleneck; no attention, gate or extra supervision."""

    def __init__(self, dim=768, hidden_dim=193):
        super().__init__()
        if dim < 1 or hidden_dim < 1:
            raise ValueError("Adapter dimensions must be positive")
        self.down = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden_dim, dim)

    def forward(self, tokens, height=None, width=None):
        if tokens.ndim != 3 or tokens.shape[-1] != self.down.in_features:
            raise ValueError("Expected BNC tokens with the recorded embedding dimension")
        if ((height is None) != (width is None)
                or (height is not None and (height < 1 or width < 1
                                           or height * width != tokens.shape[1]))):
            raise ValueError("Adapter token count does not match the spatial grid")
        return tokens + self.up(self.act(self.down(tokens)))


def replace_with_mlp_adapters(teacher, hidden_dim=193):
    """Keep the common decoder initialization and training RNG after replacement."""
    positions = [0, 2, 4, 6, 8, 10]
    if (teacher.embed_dim != 768 or teacher.adapter_positions != positions
            or set(teacher.sam_encoder._adapters) != {str(index) for index in positions}
            or any(not isinstance(teacher.adapter_map[index], FieldAwareAdapter)
                   for index in positions)):
        raise ValueError("The control requires the original six-adapter SAM ViT-B teacher")
    # Construct the original teacher first so every arm receives the same decoder.
    with preserve_random_state():
        replacements = {index: ResidualMLPAdapter(teacher.embed_dim, hidden_dim)
                        for index in positions}
        teacher.sam_encoder.clear_adapters()
        teacher.sam_encoder.register_adapters(replacements)
    teacher.adapter_map = replacements
    return teacher
