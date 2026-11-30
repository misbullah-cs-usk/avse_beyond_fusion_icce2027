import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class BaselineConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class BaselineDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class BaselineUpFreq(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=(2, 1), mode='nearest'),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class BaselineUpBoth(nn.Module):
    def __init__(self, in_channels, out_channels, outermost=False):
        super().__init__()
        layers = [nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)]
        if not outermost:
            layers.extend([nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class BaselineVisualResLayer(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1a = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1a = nn.BatchNorm2d(out_channels)
        self.conv2a = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        self.outbna = nn.BatchNorm2d(out_channels)
        self.conv1b = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1b = nn.BatchNorm2d(out_channels)
        self.conv2b = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.outbnb = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.downsample(x)
        out = self.relu(self.bn1a(self.conv1a(x)))
        out = self.conv2a(out)
        out = self.relu(self.outbna(out + residual))

        residual = out
        x = self.relu(self.bn1b(self.conv1b(out)))
        x = self.conv2b(x)
        return self.relu(self.outbnb(x + residual))


class BaselineVisualResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = BaselineVisualResLayer(64, 64, stride=1)
        self.layer2 = BaselineVisualResLayer(64, 128, stride=2)
        self.layer3 = BaselineVisualResLayer(128, 256, stride=2)
        self.layer4 = BaselineVisualResLayer(256, 512, stride=2)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)


class BaselineTCNBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class BaselineVisualFeatNet(nn.Module):
    def __init__(self, hidden_dim=256, checkpoint_path=None, freeze=False):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
        )
        self.resnet = BaselineVisualResNet()
        tcn_channels = hidden_dim * 2
        self.tcn_in = nn.Conv1d(512, tcn_channels, kernel_size=1)
        self.tcn = nn.Sequential(
            BaselineTCNBlock(tcn_channels, dilation=1),
            BaselineTCNBlock(tcn_channels, dilation=2),
            BaselineTCNBlock(tcn_channels, dilation=4),
            BaselineTCNBlock(tcn_channels, dilation=8),
        )
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        if freeze:
            for name, param in self.named_parameters():
                if not name.startswith('tcn') and not name.startswith('tcn_in'):
                    param.requires_grad = False

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(state, dict):
            state = state.get('model_state_dict', state.get('state_dict', state))
        current = self.state_dict()
        compatible = {
            key: value
            for key, value in state.items()
            if key in current and current[key].shape == value.shape
        }
        missing, unexpected = self.load_state_dict(compatible, strict=False)
        print(
            f'Loaded AVSE baseline visual checkpoint {checkpoint_path}: '
            f'{len(compatible)} tensors matched, {len(missing)} missing, {len(unexpected)} unexpected.'
        )

    def forward(self, video_frames):
        if video_frames.dim() == 5 and video_frames.size(2) == 3:
            video_frames = (
                0.2989 * video_frames[:, :, 0]
                + 0.5870 * video_frames[:, :, 1]
                + 0.1140 * video_frames[:, :, 2]
            ).unsqueeze(1)
        elif video_frames.dim() == 5 and video_frames.size(1) != 1:
            video_frames = video_frames.transpose(1, 2).contiguous()

        x = self.frontend3D(video_frames)
        batch, channels, frames, height, width = x.shape
        x = x.transpose(1, 2).reshape(batch * frames, channels, height, width)
        x = self.resnet(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = x.view(batch, frames, 512).transpose(1, 2)
        x = self.tcn(self.tcn_in(x)).transpose(1, 2)
        return x.unsqueeze(1)


class AVSEBaselineUNet(nn.Module):
    def __init__(self, filters=64, audio_only=False):
        super().__init__()
        self.audio_only = audio_only
        self.conv1 = BaselineDown(2, filters)
        self.conv2 = BaselineDown(filters, filters * 2)
        self.conv3 = BaselineConvBlock(filters * 2, filters * 4)
        self.conv4 = BaselineConvBlock(filters * 4, filters * 8)
        self.conv5 = BaselineConvBlock(filters * 8, filters * 8)
        self.conv6 = BaselineConvBlock(filters * 8, filters * 8)
        self.conv7 = BaselineConvBlock(filters * 8, filters * 8)
        self.conv8 = BaselineConvBlock(filters * 8, filters * 8)
        self.frequency_pool = nn.MaxPool2d(kernel_size=(2, 1))

        up1_in = filters * 8 if audio_only else filters * 16
        self.upconv1 = BaselineUpFreq(up1_in, filters * 8)
        self.upconv2 = BaselineUpFreq(filters * 16, filters * 8)
        self.upconv3 = BaselineUpFreq(filters * 16, filters * 8)
        self.upconv4 = BaselineUpFreq(filters * 16, filters * 8)
        self.upconv5 = BaselineUpFreq(filters * 16, filters * 4)
        self.upconv6 = BaselineUpFreq(filters * 8, filters * 2)
        self.upconv7 = BaselineUpBoth(filters * 4, filters)
        self.upconv8 = BaselineUpBoth(filters * 2, 2, outermost=True)

    def _pad(self, x, stride=32):
        _, _, height, width = x.shape
        pad_h = (stride - height % stride) % stride
        pad_w = (stride - width % stride) % stride
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(x, (left, right, top, bottom)), (left, right, top, bottom)

    def _unpad(self, x, pads):
        left, right, top, bottom = pads
        if bottom > 0:
            x = x[:, :, :-bottom]
        if top > 0:
            x = x[:, :, top:]
        if right > 0:
            x = x[:, :, :, :-right]
        if left > 0:
            x = x[:, :, :, left:]
        return x

    @staticmethod
    def _crop_to(src, target):
        return src[:, :, :target.size(2), :target.size(3)]

    @staticmethod
    def _cat_crop(src, skip):
        height = min(src.size(2), skip.size(2))
        width = min(src.size(3), skip.size(3))
        return torch.cat([src[:, :, :height, :width], skip[:, :, :height, :width]], dim=1)

    def forward(self, noisy_stft, visual_feat=None):
        feat, pads = self._pad(noisy_stft, stride=32)
        conv1feat = self.conv1(feat)
        conv2feat = self.conv2(conv1feat)
        conv3feat = self.frequency_pool(self.conv3(conv2feat))
        conv4feat = self.frequency_pool(self.conv4(conv3feat))
        conv5feat = self.frequency_pool(self.conv5(conv4feat))
        conv6feat = self.frequency_pool(self.conv6(conv5feat))
        conv7feat = self.frequency_pool(self.conv7(conv6feat))
        conv8feat = self.frequency_pool(self.conv8(conv7feat))

        if self.audio_only:
            av_feat = conv8feat
        else:
            visual_feat = visual_feat.permute(0, 3, 1, 2).contiguous()
            visual_feat = F.interpolate(visual_feat, size=conv8feat.shape[-2:], mode='bilinear', align_corners=False)
            av_feat = torch.cat([conv8feat, visual_feat], dim=1)

        x = self.upconv1(av_feat)
        x = self.upconv2(self._cat_crop(x, conv7feat))
        x = self.upconv3(self._cat_crop(x, conv6feat))
        x = self.upconv4(self._cat_crop(x, conv5feat))
        x = self.upconv5(self._cat_crop(x, conv4feat))
        x = self.upconv6(self._cat_crop(x, conv3feat))
        x = self.upconv7(self._cat_crop(x, conv2feat))
        x = self.upconv8(self._cat_crop(x, conv1feat))
        return torch.sigmoid(self._unpad(x, pads))


class AVSEBaselineModel(nn.Module):
    """PyTorch port of the official AVSE3 Keras baseline model."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Config()
        self.audio_only = self.cfg.fusion_type == 'audio_only'
        self.n_fft = self.cfg.avse_baseline_stft_size
        self.win_length = self.cfg.avse_baseline_window_size
        self.hop_length = self.cfg.avse_baseline_window_shift
        self.visual = None if self.audio_only else BaselineVisualFeatNet(
            checkpoint_path=self.cfg.pretrained_visual_path,
            freeze=self.cfg.freeze_pretrained_visual,
        )
        self.separator = AVSEBaselineUNet(audio_only=self.audio_only)

    def _stft(self, audio):
        if audio.dim() == 3:
            audio = audio.squeeze(1)
        window = torch.hann_window(self.win_length, device=audio.device, dtype=audio.dtype)
        spec = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            onesided=True,
        )
        return torch.stack([spec.real, spec.imag], dim=1)

    def _istft(self, spec, length):
        complex_spec = torch.complex(spec[:, 0], spec[:, 1])
        window = torch.hann_window(self.win_length, device=spec.device, dtype=spec.dtype)
        audio = torch.istft(
            complex_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            onesided=True,
            length=length,
        )
        return audio.unsqueeze(1)

    def forward(self, noisy_audio, video_frames=None):
        if noisy_audio.dim() == 2:
            noisy_audio = noisy_audio.unsqueeze(1)
        length = noisy_audio.size(-1)
        noisy_spec = self._stft(noisy_audio)
        noisy_tf = noisy_spec.permute(0, 1, 3, 2).contiguous()
        visual_feat = None if self.audio_only else self.visual(video_frames)
        mask_tf = self.separator(noisy_tf, visual_feat)
        if mask_tf.shape[-2:] != noisy_tf.shape[-2:]:
            mask_tf = F.interpolate(mask_tf, size=noisy_tf.shape[-2:], mode='bilinear', align_corners=False)
        enhanced_tf = noisy_tf * mask_tf
        enhanced_spec = enhanced_tf.permute(0, 1, 3, 2).contiguous()
        return self._istft(enhanced_spec, length)
