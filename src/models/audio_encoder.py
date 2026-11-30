import torch
import torch.nn as nn
import torch.nn.functional as F

class ComplexConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv_real = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.conv_imag = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        # Split into real and imaginary parts
        real, imag = x.chunk(2, dim=1)
        # Complex multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
        real_out = self.conv_real(real) - self.conv_imag(imag)
        imag_out = self.conv_imag(real) + self.conv_real(imag)
        return torch.cat([real_out, imag_out], dim=1)

class ComplexUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, feat_ch=32):
        super().__init__()
        # Encoder
        self.enc1 = ComplexConv2d(in_ch, feat_ch, kernel_size=3, padding=1)
        self.enc2 = ComplexConv2d(feat_ch, feat_ch*2, kernel_size=3, stride=2, padding=1)
        self.enc3 = ComplexConv2d(feat_ch*2, feat_ch*4, kernel_size=3, stride=2, padding=1)

        # Bottleneck
        self.bottleneck = ComplexConv2d(feat_ch*4, feat_ch*4, kernel_size=3, padding=1)

        # Decoder
        self.dec3 = ComplexConv2d(feat_ch*4 + feat_ch*4, feat_ch*2, kernel_size=3, padding=1)
        self.dec2 = ComplexConv2d(feat_ch*2 + feat_ch*2, feat_ch, kernel_size=3, padding=1)
        self.dec1 = ComplexConv2d(feat_ch + feat_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        # x: [B, 2, F, T] (real+imag)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        b = self.bottleneck(e3)

        # Decode with skip connections (complex concatenation)
        d3 = self.dec3(torch.cat([b, e3], dim=1))
        d3 = F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d2 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        return d1  # [B, 2, F, T]
