import torch.nn as nn

class Separable3DCNN(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        # Depthwise separable 3D convolution
        self.conv1 = nn.Sequential(
            # Standard 3D conv for initial feature extraction
            nn.Conv3d(in_channels, 32, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            # Spatial-only conv (H, W)
            nn.Conv3d(32, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            # Temporal-only conv (T)
            nn.Conv3d(64, out_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )
        # Aggregate time dimension
        self.pool = nn.AdaptiveAvgPool3d((1, None, None))

    def sequence_features(self, x):
        if x.dim() == 5 and x.size(1) != 3 and x.size(2) == 3:
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = self.conv1(x)
        return x.mean(dim=(-1, -2)).transpose(1, 2).contiguous()

    def forward(self, x):
        # Accept dataset layout [B, T, C, H, W] and Conv3d layout [B, C, T, H, W].
        if x.dim() == 5 and x.size(1) != 3 and x.size(2) == 3:
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = self.conv1(x)
        x = self.pool(x)  # [B, C, 1, H, W]
        return x.squeeze(2)  # [B, C, H, W]
