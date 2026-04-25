#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：CDINet-master
@File ：EM.py
@Author ：chen.zhang
@Date ：2021/2/1 9:52
"""

import torch
import torch.nn as nn
from torch import Tensor


class ChannelAttention(nn.Module):
    """
    The implementation of channel attention mechanism.
    """

    def __init__(self, channel: int, ratio: int = 4) -> None:
        """
        Args:
            channel: Number of channels for the input features.
            ratio: The node compression ratio in the full connection layer.
        """
        super(ChannelAttention, self).__init__()
        # global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1) # 2 dimensional pooling, set the result mean as dim 1
        # fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // ratio),
            nn.ReLU(True),
            nn.Linear(channel // ratio, channel)
        )
        self.sigmoid = nn.Sigmoid()
    # [b 256 64 64]
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: The input feature.

        Returns the feature via channel attention.
        """
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c) #  [b 256 1 1] [b 256]
        y = self.fc(y) # [b 256]
        y = self.sigmoid(y).view(b, c, 1, 1) # [b 256 1 1] 256 channel att weights
        out = torch.mul(x, y) # [b 256 64 64]

        return out


class SpatialAttention(nn.Module):
    """
    The implementation of spatial attention mechanism.
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    # [b 256 64 64]
    def forward(self, x):
        """
        Args:
            x: The input feature.

        Returns: A weight map of spatial attention, the size is (b, 1, h, w).

        """
        max_out, _ = torch.max(x, dim=1, keepdim=True) # [b 1 64 64]
        x = max_out
        x = self.conv1(x) # [b 1 64 64]
        weight_map = self.sigmoid(x) # [b 1 64 64]

        return weight_map


class RDE(nn.Module):
    """
    The implementation of RGB-induced details enhancement module.
    """

    def __init__(self, channel: int) -> None:
        super(RDE, self).__init__()
        self.conv_pool = nn.Sequential(
            nn.Conv2d(channel * 2, channel, kernel_size=1), # channel half size
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        )

        self.conv1 = nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False) # same padding
        self.conv2 = nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False)
    # [b 64 256 256] [b 64 256 256]
    def forward(self, input_rgb: Tensor, input_depth: Tensor) -> Tensor:
        rgbd = torch.cat([input_rgb, input_depth], dim=1) # [b 128 256 256]
        feature_pool = self.conv_pool(rgbd) # [b 64 256 256]

        x, _ = torch.max(input_depth, dim=1, keepdim=True) # [b 1 256 256]
        x = self.conv2(self.conv1(x)) # [b 1 256 256]
        mask = torch.sigmoid(x) # [b 1 256 256]

        depth_enhance = feature_pool * mask + input_depth # with skip connect

        return depth_enhance # [b 64 256 256]


class DSE(nn.Module):
    """
    The implementation of depth-induced semantic enhancement module.
    """
    def __init__(self, channel: int, ratio: int = 4) -> None:
        super(DSE, self).__init__()
        self.sa1 = SpatialAttention(kernel_size=3)
        self.sa2 = SpatialAttention(kernel_size=3)

        self.ca1 = ChannelAttention(channel, ratio)
        self.ca2 = ChannelAttention(channel, ratio)
    # [b 256 64 64] [b 256 64 64]
    def forward(self, input_rgb, input_depth):
        # attention level
        map_depth = self.sa1(input_depth) # [b 1 64 64]
        input_rgb_sa = input_rgb.mul(map_depth) + input_rgb # [b 256 64 64] mul with rgb
        input_rgb_sa_ca = self.ca1(input_rgb_sa) # [b 256 64 64]
        
        # feature level
        map_depth2 = self.sa2(input_depth) # [b 1 64 64]
        input_depth_sa = input_depth.mul(map_depth2) + input_depth # # [b 256 64 64] mul with depth
        input_depth_sa_ca = self.ca2(input_depth_sa) # [b 256 64 64]

        return input_rgb_sa_ca + input_depth_sa_ca, input_depth_sa_ca
