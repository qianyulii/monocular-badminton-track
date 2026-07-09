"""TrackNetV3 tracking-network architecture.

Adapted from https://github.com/qaz812345/TrackNetV3 (MIT License).
"""

import torch
from torch import nn


class Conv2DBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, inputs):
        return self.relu(self.bn(self.conv(inputs)))


class Double2DConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_channels, out_channels)
        self.conv_2 = Conv2DBlock(out_channels, out_channels)

    def forward(self, inputs):
        return self.conv_2(self.conv_1(inputs))


class Triple2DConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_channels, out_channels)
        self.conv_2 = Conv2DBlock(out_channels, out_channels)
        self.conv_3 = Conv2DBlock(out_channels, out_channels)

    def forward(self, inputs):
        return self.conv_3(self.conv_2(self.conv_1(inputs)))


class TrackNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down_block_1 = Double2DConv(in_channels, 64)
        self.down_block_2 = Double2DConv(64, 128)
        self.down_block_3 = Triple2DConv(128, 256)
        self.bottleneck = Triple2DConv(256, 512)
        self.up_block_1 = Triple2DConv(768, 256)
        self.up_block_2 = Double2DConv(384, 128)
        self.up_block_3 = Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.upsample = nn.Upsample(scale_factor=2)

    def forward(self, inputs):
        x1 = self.down_block_1(inputs)
        x2 = self.down_block_2(self.pool(x1))
        x3 = self.down_block_3(self.pool(x2))
        x = self.bottleneck(self.pool(x3))
        x = self.up_block_1(torch.cat((self.upsample(x), x3), dim=1))
        x = self.up_block_2(torch.cat((self.upsample(x), x2), dim=1))
        x = self.up_block_3(torch.cat((self.upsample(x), x1), dim=1))
        return torch.sigmoid(self.predictor(x))
