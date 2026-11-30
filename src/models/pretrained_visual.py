import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.PReLU(planes)
        self.relu2 = nn.PReLU(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu2(out + residual)


class ResNetTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.layer1 = self._make_layer(64, blocks=2)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)


class PretrainedResNetVisualEncoder(nn.Module):
    def __init__(self, out_channels=64, checkpoint_path=None, freeze=False):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.PReLU(64),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.trunk = ResNetTrunk()
        self.proj = nn.Linear(512, out_channels)

        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        if freeze:
            for name, param in self.named_parameters():
                if not name.startswith('proj.'):
                    param.requires_grad = False

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
        current = self.state_dict()
        compatible = {
            key: value
            for key, value in state.items()
            if key in current and current[key].shape == value.shape
        }
        missing, unexpected = self.load_state_dict(compatible, strict=False)
        print(
            f'Loaded visual checkpoint {checkpoint_path}: '
            f'{len(compatible)} tensors matched, {len(missing)} missing, {len(unexpected)} unexpected.'
        )

    def _to_channels_first(self, x):
        if x.dim() == 5 and x.size(1) != 3 and x.size(2) == 3:
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        return x

    def sequence_features(self, x):
        x = self._to_channels_first(x)
        if x.size(1) == 3:
            x = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        x = self.frontend3D(x)
        batch, channels, frames, height, width = x.shape
        x = x.transpose(1, 2).reshape(batch * frames, channels, height, width)
        x = self.trunk(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = self.proj(x)
        return x.view(batch, frames, -1)

    def forward(self, x):
        seq = self.sequence_features(x)
        return seq.mean(dim=1).unsqueeze(-1).unsqueeze(-1)
