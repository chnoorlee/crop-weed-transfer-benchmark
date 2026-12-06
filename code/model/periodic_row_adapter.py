"""Candidate periodic-row adapter for frozen agricultural ViT features.

This module is an isolated research prototype. It does not modify the legacy
FAA implementation and it makes no accuracy or novelty claim.
"""

import math

import torch
from torch import nn

from .faa import FieldAwareAdapter
from .public_distillation import preserve_random_state


_NORMAL_STEPS = ((0, 1), (1, 0), (1, 1), (1, -1))
_TANGENT_STEPS = ((1, 0), (0, 1), (1, -1), (1, 1))
_TAP_OFFSETS = (-2, -1, 0, 1, 2)


class PeriodicRowAdapter(nn.Module):
    """Residual bottleneck routed by detached row orientation and periodicity."""

    def __init__(self, dim=768, hidden_dim=192, max_dilation=4,
                 min_frequency=None, max_frequency=0.25):
        super().__init__()
        if dim < 1 or hidden_dim < 1 or max_dilation < 1:
            raise ValueError("Adapter dimensions and dilation must be positive")
        if min_frequency is not None and not 0 < min_frequency <= max_frequency:
            raise ValueError("Frequency bounds are inconsistent")
        if not 0 < max_frequency <= 0.5:
            raise ValueError("Maximum frequency must be in (0, 0.5]")
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.max_dilation = max_dilation
        self.min_frequency = min_frequency
        self.max_frequency = max_frequency
        self.down = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden_dim, dim)
        self.row_kernel = nn.Parameter(torch.zeros(hidden_dim, len(_TAP_OFFSETS)))
        self.cross_kernel = nn.Parameter(torch.zeros(hidden_dim, len(_TAP_OFFSETS)))
        self.path_mix_logits = nn.Parameter(torch.zeros(hidden_dim, 2))

    @staticmethod
    def _validate_grid(tokens, height, width, expected_dim):
        if tokens.ndim != 3 or tokens.shape[-1] != expected_dim:
            raise ValueError("Expected BNC tokens with the recorded embedding dimension")
        if (height is None or width is None or height < 4 or width < 4
                or height * width != tokens.shape[1]):
            raise ValueError("Adapter tokens require a matching spatial grid of at least 4 x 4")

    def estimate_periodicity(self, features):
        """Return detached normal route, period, dilation and confidence tensors."""
        if features.ndim != 4 or features.shape[1] != self.hidden_dim:
            raise ValueError("Expected BCHW hidden features")
        batch, _, height, width = features.shape
        if height < 4 or width < 4:
            raise ValueError("Spectral routing requires a spatial grid of at least 4 x 4")
        with torch.autocast(device_type=features.device.type, enabled=False):
            energy = features.detach().float().square().mean(dim=1)
            energy = energy - energy.mean(dim=(-2, -1), keepdim=True)
            window_y = torch.hann_window(height, periodic=False, device=features.device,
                                         dtype=torch.float32)
            window_x = torch.hann_window(width, periodic=False, device=features.device,
                                         dtype=torch.float32)
            power = torch.fft.rfft2(energy * window_y[:, None] * window_x[None, :]).abs().square()

            frequency_y = torch.fft.fftfreq(height, device=features.device, dtype=torch.float32)
            frequency_x = torch.fft.rfftfreq(width, device=features.device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(frequency_y, frequency_x, indexing="ij")
            radial = torch.sqrt(grid_y.square() + grid_x.square())
            lower = self.min_frequency or (1.0 / max(height, width))
            valid = (radial >= lower) & (radial <= self.max_frequency)
            if not bool(valid.any()):
                raise ValueError("No spectral candidates remain inside the frequency bounds")

            flat_power = power.flatten(1)
            flat_valid = valid.flatten()
            selected_power = flat_power.masked_fill(~flat_valid[None, :], -torch.inf)
            peak_power, peak_index = selected_power.max(dim=1)
            valid_mean = (flat_power * flat_valid).sum(dim=1) / flat_valid.sum()
            ratio = torch.where(valid_mean > 0, peak_power / valid_mean, torch.zeros_like(peak_power))
            confidence = ((ratio - 1.0) / (ratio + 1.0).clamp_min(1e-12)).clamp(0.0, 1.0)

            flat_y, flat_x, flat_radial = grid_y.flatten(), grid_x.flatten(), radial.flatten()
            peak_y, peak_x = flat_y[peak_index], flat_x[peak_index]
            peak_radial = flat_radial[peak_index].clamp_min(1e-12)
            unit_frequency = torch.stack((peak_y / peak_radial, peak_x / peak_radial), dim=1)
            normals = features.new_tensor(_NORMAL_STEPS, dtype=torch.float32)
            normals = normals / normals.square().sum(dim=1, keepdim=True).sqrt()
            orientation = (unit_frequency @ normals.T).abs().argmax(dim=1)
            period = peak_radial.reciprocal()
            dilation = torch.round(period / 2.0).to(torch.long).clamp(1, self.max_dilation)
        return {"orientation": orientation.detach(), "period": period.detach(),
                "dilation": dilation.detach(), "confidence": confidence.detach()}

    @staticmethod
    def _replicated_shift(features, delta_y, delta_x):
        """Integer per-sample shift with replication semantics and no wraparound."""
        batch, channels, height, width = features.shape
        if delta_y.shape != (batch,) or delta_x.shape != (batch,):
            raise ValueError("Each sample requires one two-dimensional shift")
        y = torch.arange(height, device=features.device)[None, :, None]
        x = torch.arange(width, device=features.device)[None, None, :]
        y = (y + delta_y[:, None, None]).clamp(0, height - 1)
        x = (x + delta_x[:, None, None]).clamp(0, width - 1)
        linear = (y * width + x).expand(batch, height, width).reshape(batch, 1, -1)
        linear = linear.expand(batch, channels, -1)
        return torch.gather(features.flatten(2), 2, linear).reshape_as(features)

    def _directional_context(self, features, orientation, dilation):
        normal_steps = torch.tensor(_NORMAL_STEPS, device=features.device, dtype=torch.long)
        tangent_steps = torch.tensor(_TANGENT_STEPS, device=features.device, dtype=torch.long)
        normals = normal_steps[orientation]
        tangents = tangent_steps[orientation]
        row_weights = self.row_kernel.softmax(dim=-1)
        cross_weights = self.cross_kernel - self.cross_kernel.mean(dim=-1, keepdim=True)
        row_context = torch.zeros_like(features)
        cross_context = torch.zeros_like(features)
        for tap, offset in enumerate(_TAP_OFFSETS):
            row_shift = tangents * offset
            cross_shift = normals * (offset * dilation[:, None])
            row_context = row_context + self._replicated_shift(
                features, row_shift[:, 0], row_shift[:, 1]) * row_weights[:, tap][None, :, None, None]
            cross_context = cross_context + self._replicated_shift(
                features, cross_shift[:, 0], cross_shift[:, 1]) * cross_weights[:, tap][None, :, None, None]
        mixture = self.path_mix_logits.softmax(dim=-1)
        return (row_context * mixture[:, 0][None, :, None, None]
                + cross_context * mixture[:, 1][None, :, None, None])

    def forward(self, tokens, height=None, width=None):
        self._validate_grid(tokens, height, width, self.dim)
        batch = tokens.shape[0]
        hidden = self.act(self.down(tokens)).transpose(1, 2).reshape(
            batch, self.hidden_dim, height, width)
        route = self.estimate_periodicity(hidden)
        directional = self._directional_context(hidden, route["orientation"], route["dilation"])
        confidence = route["confidence"].to(hidden.dtype)[:, None, None, None]
        adapted = hidden + confidence * (directional - hidden)
        return tokens + self.up(adapted.flatten(2).transpose(1, 2))


def periodic_row_complexity(patch_height=32, patch_width=32, dim=768,
                            hidden_dim=192, insertion_points=6):
    """Count projections/filter products and disclose non-MAC spectral work separately."""
    if min(patch_height, patch_width, dim, hidden_dim, insertion_points) < 1:
        raise ValueError("Complexity dimensions must be positive")
    tokens = patch_height * patch_width
    per_adapter_projection_macs = 2 * tokens * dim * hidden_dim
    per_adapter_filter_multiplications = 12 * tokens * hidden_dim
    fft_complex_operation_proxy = 5 * tokens * math.log2(max(tokens, 2))
    return {
        "patch_grid": [patch_height, patch_width],
        "tokens": tokens,
        "insertion_points": insertion_points,
        "projection_macs": per_adapter_projection_macs * insertion_points,
        "directional_filter_multiplications": per_adapter_filter_multiplications * insertion_points,
        "counted_projection_filter_products": (
            per_adapter_projection_macs + per_adapter_filter_multiplications) * insertion_points,
        "fft_complex_operation_proxy": fft_complex_operation_proxy * insertion_points,
        "fft_proxy_is_not_macs": True,
        "excluded": ["energy reduction", "FFT constants", "argmax", "gather", "softmax",
                     "GELU", "bias", "residual and blend", "SAM", "decoder", "backward"],
    }


def replace_with_periodic_row_adapters(teacher, hidden_dim=192):
    """Replace the original six FAAs without changing decoder or random streams."""
    positions = [0, 2, 4, 6, 8, 10]
    if (teacher.embed_dim != 768 or teacher.adapter_positions != positions
            or set(teacher.sam_encoder._adapters) != {str(index) for index in positions}
            or any(not isinstance(teacher.adapter_map[index], FieldAwareAdapter)
                   for index in positions)):
        raise ValueError("The candidate requires the original six-adapter SAM ViT-B teacher")
    with preserve_random_state():
        replacements = {index: PeriodicRowAdapter(teacher.embed_dim, hidden_dim)
                        for index in positions}
        teacher.sam_encoder.clear_adapters()
        teacher.sam_encoder.register_adapters(replacements)
    teacher.adapter_map = replacements
    return teacher

