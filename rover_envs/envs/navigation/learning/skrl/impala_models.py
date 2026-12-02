"""Trainable IMPALA encoders for flattened stereo CD observations.

The CNN follows OpenAI's IMPALA implementation, including its residual scaling:
https://github.com/openai/phasic-policy-gradient/blob/master/phasic_policy_gradient/impala_cnn.py
"""

import math

import torch
from skrl.models.torch.base import Model as BaseModel
from skrl.models.torch.deterministic import DeterministicMixin
from skrl.models.torch.gaussian import GaussianMixin
from torch import nn
from torch.nn import functional as F

from rover_envs.learning.models.base_models import get_activation
from rover_envs.learning.models.registry import register_model


def _normed_init(layer, scale=1.0):
    """Give each output filter/row the reference L2 norm and zero its bias."""
    with torch.no_grad():
        norms = layer.weight.flatten(1).norm(dim=1)
        layer.weight.mul_((scale / norms).reshape(-1, *([1] * (layer.weight.ndim - 1))))
        layer.bias.zero_()
    return layer


class ImpalaResidualBlock(nn.Module):
    """Two preactivation convolutions with an identity residual connection."""

    def __init__(self, channels, scale):
        super().__init__()
        self.conv0 = _normed_init(nn.Conv2d(channels, channels, 3, padding=1), math.sqrt(scale))
        self.conv1 = _normed_init(nn.Conv2d(channels, channels, 3, padding=1), math.sqrt(scale))

    def forward(self, x):
        residual = self.conv0(F.relu(x))
        residual = self.conv1(F.relu(residual))
        return x + residual


class ImpalaCDEncoder(nn.Module):
    """Convert flattened HWC CD frames into a trainable 256-dimensional latent."""

    def __init__(self, input_shape=(180, 320, 2), channels=(16, 32, 32), out_features=256):
        super().__init__()
        if len(input_shape) != 3 or any(size <= 0 for size in input_shape):
            raise ValueError("IMPALA encoder input_shape must contain positive HWC dimensions.")
        if not channels or any(size <= 0 for size in channels) or out_features <= 0:
            raise ValueError("IMPALA encoder channels and output size must be positive.")
        self.input_height, self.input_width, self.input_channels = input_shape
        self.input_size = math.prod(input_shape)
        self.out_features = out_features

        # Keep pools as direct children for the existing encoder visualization hooks.
        self.encoder_layers = nn.ModuleList()
        height, width, in_channels = input_shape
        residual_scale = 1.0 / math.sqrt(len(channels) * 2)
        for out_channels in channels:
            self.encoder_layers.extend(
                [
                    _normed_init(nn.Conv2d(in_channels, out_channels, 3, padding=1)),
                    nn.MaxPool2d(3, stride=2, padding=1),
                    ImpalaResidualBlock(out_channels, residual_scale),
                    ImpalaResidualBlock(out_channels, residual_scale),
                ]
            )
            height, width = (height + 1) // 2, (width + 1) // 2
            in_channels = out_channels
        self.mlps = nn.Sequential(
            nn.ReLU(),
            nn.Flatten(),
            _normed_init(nn.Linear(in_channels * height * width, out_features), scale=1.4),
            nn.ReLU(),
        )

    def forward(self, observations):
        if observations.ndim != 2 or observations.shape[1] != self.input_size:
            raise ValueError(f"IMPALA encoder expects flattened HWC input with {self.input_size} values per sample.")
        x = observations.reshape(-1, self.input_height, self.input_width, self.input_channels)
        # CD values are OFF=0, no event=0.5, ON=1. Preserve polarity and center inactivity.
        x = (2.0 * x - 1.0).permute(0, 3, 1, 2).contiguous()
        for layer in self.encoder_layers:
            x = layer(x)
        return self.mlps(x)


class _CDImpalaModel(BaseModel):
    """Common scalar/visual fusion and MLP for independently owned encoders."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        output_size,
        mlp_input_size=5,
        mlp_layers=(256, 160, 128),
        mlp_activation="leaky_relu",
        encoder_input_size=115200,
        encoder_input_shape=(180, 320, 2),
        encoder_layers=(16, 32, 32),
        encoder_output_size=256,
    ):
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        if encoder_input_size != math.prod(encoder_input_shape):
            raise ValueError("encoder_input_size must equal the product of encoder_input_shape (HWC).")
        if mlp_input_size <= 0 or any(size <= 0 for size in mlp_layers):
            raise ValueError("Scalar input size and MLP widths must be positive.")
        self.mlp_input_size = mlp_input_size
        self.encoder_input_size = encoder_input_size
        self.encoder = ImpalaCDEncoder(encoder_input_shape, encoder_layers, encoder_output_size)
        self.mlp = nn.ModuleList()
        in_features = mlp_input_size + self.encoder.out_features
        for width in mlp_layers:
            self.mlp.extend([nn.Linear(in_features, width), get_activation(mlp_activation)])
            in_features = width
        self.mlp.append(nn.Linear(in_features, output_size))

    def _forward(self, observations):
        expected_size = self.mlp_input_size + self.encoder_input_size
        if observations.ndim != 2 or observations.shape[1] != expected_size:
            raise ValueError(
                f"Stereo CD IMPALA expects {expected_size} values: scalars followed by flattened HWC frames."
            )
        scalars = observations[:, :self.mlp_input_size]
        latent = self.encoder(observations[:, self.mlp_input_size:])
        x = torch.cat([scalars, latent], dim=1)
        for layer in self.mlp:
            x = layer(x)
        return x


@register_model("GaussianPolicyCDImpala")
class GaussianPolicyCDImpala(GaussianMixin, _CDImpalaModel):
    """Gaussian PPO actor with a trainable stereo-CD IMPALA encoder."""

    def __init__(self, observation_space, action_space, device, **kwargs):
        action_size = action_space.shape[0]
        _CDImpalaModel.__init__(self, observation_space, action_space, device, action_size, **kwargs)
        GaussianMixin.__init__(
            self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0, reduction="sum"
        )
        self.mlp.append(nn.Tanh())
        self.log_std_parameter = nn.Parameter(torch.zeros(action_size))

    def compute(self, inputs, role="actor"):
        return self._forward(inputs["observations"]), {"log_std": self.log_std_parameter}


@register_model("ValueNetworkCDImpala")
class ValueNetworkCDImpala(DeterministicMixin, _CDImpalaModel):
    """PPO critic with its own trainable stereo-CD IMPALA encoder."""

    def __init__(self, observation_space, action_space, device, **kwargs):
        _CDImpalaModel.__init__(self, observation_space, action_space, device, 1, **kwargs)
        DeterministicMixin.__init__(self, clip_actions=False)

    def compute(self, inputs, role="critic"):
        return self._forward(inputs["observations"]), {}
