import torch
import torch.nn as nn
from typing import Sequence, Dict, Any
from huggingface_hub import PyTorchModelHubMixin


DEFAULT_KERNEL_SIZES = (7, 5, 3, 3, 3)
DEFAULT_DEPTHS = (128, 256, 512, 1024, 1024)


class Block3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, gn_groups=16, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.GroupNorm(gn_groups, out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return self.relu(x)


class FoldVisionEncoder(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="FoldVision",
    pipeline_tag="feature-extraction",
):
    """
    Encoder-only model: returns a 1024-d embedding.
    Architecture matches your pretrained trunk:
      Layer0: Block(stride=2) + MaxPool
      Layer1: 2 Blocks + MaxPool
      Layer2: 2 Blocks + MaxPool
      Layer3: 2 Blocks + MaxPool
      Layer4: 2 Blocks + MaxPool
      then AdaptiveAvgPool + flatten
    """

    def __init__(
        self,
        channels: int = 5,
        num_layers: int = 5,
        kernel_sizes: Sequence[int] = DEFAULT_KERNEL_SIZES,
        depths: Sequence[int] = DEFAULT_DEPTHS,
        gn_groups: int = 16,
    ):
        super().__init__()

        kernel_sizes = list(kernel_sizes)
        depths = list(depths)

        if len(kernel_sizes) != num_layers:
            raise ValueError("Length of kernel_sizes must equal num_layers.")
        if len(depths) != num_layers:
            raise ValueError("Length of depths must equal num_layers.")

        self.channels = int(channels)
        self.num_layers = int(num_layers)
        self.kernel_sizes = kernel_sizes
        self.depths = depths
        self.gn_groups = int(gn_groups)  # kept for config clarity

        self.layers = nn.ModuleList()
        in_channels = self.channels

        # --- Layer 0 ---
        out_channels = depths[0]
        k = kernel_sizes[0]
        p = k // 2
        layer0 = nn.Sequential(
            Block3D(in_channels, out_channels, kernel_size=k, stride=2, padding=p, gn_groups=self.gn_groups),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        self.layers.append(layer0)
        in_channels = out_channels

        # --- Layer 1 ---
        out_channels = depths[1]
        k = kernel_sizes[1]
        p = k // 2
        layer1 = nn.Sequential(
            Block3D(in_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            Block3D(out_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        self.layers.append(layer1)
        in_channels = out_channels

        # --- Layer 2 ---
        out_channels = depths[2]
        k = kernel_sizes[2]
        p = k // 2
        layer2 = nn.Sequential(
            Block3D(in_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            Block3D(out_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        self.layers.append(layer2)
        in_channels = out_channels

        # --- Layer 3 ---
        out_channels = depths[3]
        k = kernel_sizes[3]
        p = k // 2
        layer3 = nn.Sequential(
            Block3D(in_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            Block3D(out_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        self.layers.append(layer3)
        in_channels = out_channels

        # --- Layer 4 ---
        out_channels = depths[4]
        k = kernel_sizes[4]
        p = k // 2
        layer4 = nn.Sequential(
            Block3D(in_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            Block3D(out_channels, out_channels, kernel_size=k, stride=1, padding=p, gn_groups=self.gn_groups),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        self.layers.append(layer4)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # (B, 1024)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    def get_hf_config(self) -> Dict[str, Any]:
        return {
            "channels": self.channels,
            "num_layers": self.num_layers,
            "kernel_sizes": self.kernel_sizes,
            "depths": self.depths,
            "gn_groups": self.gn_groups,
        }
