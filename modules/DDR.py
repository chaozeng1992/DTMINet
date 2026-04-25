#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：CDINet-master
@File ：DDR.py
@Author ：chen.zhang
@Date ：2021/2/1 9:55
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from typing import List
# dependency for DDR
class BaseConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1,
                 groups=1, bias=True) -> None:
        super(BaseConv2d, self).__init__()
        self.basicconv = nn.Sequential(
            nn.Conv2d(in_planes,
                      out_planes,
                      kernel_size=kernel_size,
                      stride=stride,
                      padding=padding,
                      dilation=dilation,
                      groups=groups,
                      bias=bias),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.basicconv(x)



# dependency for saliency decoder
class Classifier_Module(nn.Module):
    def __init__(self,dilation_series,padding_series,NoLabels, input_channel):
        super(Classifier_Module, self).__init__()
        self.conv2d_list = nn.ModuleList()
        for dilation,padding in zip(dilation_series,padding_series):
            self.conv2d_list.append(nn.Conv2d(input_channel,NoLabels,kernel_size=3,stride=1, padding =padding, dilation = dilation,bias = True))
        for m in self.conv2d_list:
            m.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.conv2d_list[0](x)
        for i in range(len(self.conv2d_list)-1):
            out += self.conv2d_list[i+1](x)
        return out
## Channel Attention (CA) Layer
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
                nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y
## Residual Channel Attention Block (RCAB)
class RCAB(nn.Module):
    # paper: Image Super-Resolution Using Very DeepResidual Channel Attention Networks
    # input: B*C*H*W
    # output: B*C*H*W
    def __init__(
        self, n_feat, kernel_size=3, reduction=16,
        bias=True, bn=False, act=nn.ReLU(True), res_scale=1):

        super(RCAB, self).__init__()
        modules_body = []
        for i in range(2):
            modules_body.append(self.default_conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn: modules_body.append(nn.BatchNorm2d(n_feat))
            if i == 0: modules_body.append(act)
        modules_body.append(CALayer(n_feat, reduction))
        self.body = nn.Sequential(*modules_body)
        self.res_scale = res_scale

    def default_conv(self, in_channels, out_channels, kernel_size, bias=True):
        return nn.Conv2d(in_channels, out_channels, kernel_size,padding=(kernel_size // 2), bias=bias)

    def forward(self, x):
        res = self.body(x)
        #res = self.body(x).mul(self.res_scale)
        res += x
        return res

# Decoder
class DDR(nn.Module):
    """
    The implementation of Dense Decoding Reconstruction (DDR) structure.
    """

    def __init__(self, channels: List[int]) -> None:
        """
        Args:
            channels: It should a list which denotes the same channels
                      of encoder side outputs(skip connection features).
        """
        super(DDR, self).__init__()

        # decoder layer 5
        self.conv5 = nn.Sequential(
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[3]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 4
        self.conv4 = nn.Sequential(
            BaseConv2d(channels[3] * 2, channels[3]),
            BaseConv2d(channels[3], channels[3]),
            BaseConv2d(channels[3], channels[2]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 3
        self.conv3 = nn.Sequential(
            BaseConv2d(channels[2] * 2, channels[2]),
            BaseConv2d(channels[2], channels[2]),
            BaseConv2d(channels[2], channels[1]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 2
        self.conv2 = nn.Sequential(
            BaseConv2d(channels[1] * 2, channels[1]),
            BaseConv2d(channels[1], channels[0]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 1
        self.conv1 = nn.Sequential(
            BaseConv2d(channels[0] * 2, channels[0]),
            BaseConv2d(channels[0], 3) # output channel 3
        )

        self.c1 = nn.Sequential(
            BaseConv2d(channels[4], channels[3], kernel_size=1, padding=0),
            nn.Conv2d(channels[3], channels[3], kernel_size=3, padding=1)
        )

        self.c2 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3], channels[2], kernel_size=1, padding=0),
            nn.Conv2d(channels[2], channels[2], kernel_size=3, padding=1)
        )

        self.c3 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2], channels[1],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1)
        )

        self.c4 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2] + channels[1], channels[0],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1)
        )

        # decoder out
        self.conv_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)
    #     self._initialize_weights()
    #
    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, (nn.Conv2d, nn.Linear)):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0.0)
    # [b 64 256 256] [b 128 128 128] [b 256 64 64] [b 512 32 32] [b 512 16 16] list from 5 conv layer output
    def forward(self, decoder_list: List[Tensor]) -> Tensor:
        # assert len(decoder_list) == 5

        # decoder layer 5
        decoder_map5 = self.conv5(decoder_list[4])  # [b, 512, 32, 32]
        # decoder_map5 = self.conv5(decoder_list[5] + decoder_list[4])  # [b, 512, 32, 32]

        # decoder layer 4
        semantic_block4 = self.c1(F.interpolate(decoder_list[4], scale_factor=2)) # [b, 512, 32, 32]
        assert semantic_block4.size() == decoder_list[3].size()
        short4 = torch.mul(semantic_block4, decoder_list[3]) + decoder_list[3] # [b, 512, 32, 32]
        decoder_map4_input = torch.cat([decoder_map5, short4], dim=1) # [b, 1024, 32, 32]
        decoder_map4 = self.conv4(decoder_map4_input)  # [b, 256, 64, 64]

        # decoder layer 3
        semantic_block3 = self.c2(
            torch.cat([F.interpolate(decoder_list[4], scale_factor=4),
                       F.interpolate(decoder_list[3], scale_factor=2)], dim=1)) # [b, 256, 64, 64]
        assert semantic_block3.size() == decoder_list[2].size()
        short3 = torch.mul(semantic_block3, decoder_list[2]) + decoder_list[2] # [b, 256, 64, 64]
        decoder_map3_input = torch.cat([decoder_map4, short3], dim=1) # [b, 512, 64, 64]
        decoder_map3 = self.conv3(decoder_map3_input)  # [b, 128, 128, 128]

        # decoder layer 2
        semantic_block2 = self.c3(
            torch.cat([F.interpolate(decoder_list[4], scale_factor=8),
                       F.interpolate(decoder_list[3], scale_factor=4),
                       F.interpolate(decoder_list[2], scale_factor=2)], dim=1)) # [b, 128, 128, 128]
        assert semantic_block2.size() == decoder_list[1].size()
        short2 = torch.mul(semantic_block2, decoder_list[1]) + decoder_list[1] # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input = torch.cat([decoder_map3, short2], dim=1) # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2 = self.conv2(decoder_map2_input)  # [b, 64, 256, 256]

        # decoder layer 1
        semantic_block1 = self.c4(
            torch.cat([F.interpolate(decoder_list[4], scale_factor=16),
                       F.interpolate(decoder_list[3], scale_factor=8),
                       F.interpolate(decoder_list[2], scale_factor=4),
                       F.interpolate(decoder_list[1], scale_factor=2)], dim=1)) # [b, 64, 256, 256]
        assert semantic_block1.size() == decoder_list[0].size()
        short1 = torch.mul(semantic_block1, decoder_list[0]) + decoder_list[0] # [b, 64, 256, 256]
        decoder_map1_input = torch.cat([decoder_map2, short1], dim=1) # [b, 128, 256, 256]
        decoder_map1 = self.conv1(decoder_map1_input)  # [b, 3, 256, 256]

        # decoder out
        smap = self.conv_map(decoder_map1)  # [b, 1, 256, 256]

        return smap
# use plain shared one branch inputing fused features
class DDR_plain(nn.Module):
    """
    The implementation of Dense Decoding Reconstruction (DDR) structure.
    """

    def __init__(self, channels: List[int]) -> None:
        """
        Args:
            channels: It should a list which denotes the same channels
                      of encoder side outputs(skip connection features).
        """
        super(DDR_plain, self).__init__()

        # decoder layer 5
        self.conv5 = nn.Sequential(
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[3]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 4
        self.conv4 = nn.Sequential(
            BaseConv2d(channels[3] * 2, channels[3]),
            BaseConv2d(channels[3], channels[3]),
            BaseConv2d(channels[3], channels[2]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 3
        self.conv3 = nn.Sequential(
            BaseConv2d(channels[2] * 2, channels[2]),
            BaseConv2d(channels[2], channels[2]),
            BaseConv2d(channels[2], channels[1]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 2
        self.conv2 = nn.Sequential(
            BaseConv2d(channels[1] * 2, channels[1]),
            BaseConv2d(channels[1], channels[0]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 1
        self.conv1 = nn.Sequential(
            BaseConv2d(channels[0] * 2, channels[0]),
            BaseConv2d(channels[0], 3) # output channel 3
        )

        self.c1 = nn.Sequential(
            BaseConv2d(channels[4], channels[3], kernel_size=1, padding=0),
            nn.Conv2d(channels[3], channels[3], kernel_size=3, padding=1)
        )

        self.c2 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3], channels[2], kernel_size=1, padding=0),
            nn.Conv2d(channels[2], channels[2], kernel_size=3, padding=1)
        )

        self.c3 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2], channels[1],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1)
        )

        self.c4 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2] + channels[1], channels[0],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1)
        )

        # decoder out
        self.conv_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)
    #     self._initialize_weights()
    #
    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, (nn.Conv2d, nn.Linear)):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0.0)
    # [b 64 256 256] [b 128 128 128] [b 256 64 64] [b 512 32 32] [b 512 16 16] list from 5 conv layer output
    def forward(self, decoder_list: List[Tensor]) -> Tensor:
        # assert len(decoder_list) == 5

        # decoder layer 5
        decoder_map5 = self.conv5(decoder_list[4])  # [b, 512, 32, 32]

        # decoder layer 4

        short4 =  decoder_list[3] # [b, 512, 32, 32]
        decoder_map4_input = torch.cat([decoder_map5, short4], dim=1) # [b, 1024, 32, 32]
        decoder_map4 = self.conv4(decoder_map4_input)  # [b, 256, 64, 64]

        # decoder layer 3

        short3 =  decoder_list[2] # [b, 256, 64, 64]
        decoder_map3_input = torch.cat([decoder_map4, short3], dim=1) # [b, 512, 64, 64]
        decoder_map3 = self.conv3(decoder_map3_input)  # [b, 128, 128, 128]

        # decoder layer 2

        short2 = decoder_list[1] # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input = torch.cat([decoder_map3, short2], dim=1) # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2 = self.conv2(decoder_map2_input)  # [b, 64, 256, 256]

        # decoder layer 1

        short1 = decoder_list[0] # [b, 64, 256, 256]
        decoder_map1_input = torch.cat([decoder_map2, short1], dim=1) # [b, 128, 256, 256]
        decoder_map1 = self.conv1(decoder_map1_input)  # [b, 3, 256, 256]

        # decoder out
        smap = self.conv_map(decoder_map1)  # [b, 1, 256, 256]

        return smap
# use Siamese decoding branch
class DDR_siamese(nn.Module):
    """
    The implementation of Dense Decoding Reconstruction (DDR) structure.
    """

    def __init__(self, channels: List[int]) -> None:
        """
        Args:
            channels: It should a list which denotes the same channels
                      of encoder side outputs(skip connection features).
        """
        super(DDR_siamese, self).__init__()

        # decoder layer 5
        self.conv5 = nn.Sequential(
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[3]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 4
        self.conv4 = nn.Sequential(
            BaseConv2d(channels[3] * 2, channels[3]),
            BaseConv2d(channels[3], channels[3]),
            BaseConv2d(channels[3], channels[2]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 3
        self.conv3 = nn.Sequential(
            BaseConv2d(channels[2] * 2, channels[2]),
            BaseConv2d(channels[2], channels[2]),
            BaseConv2d(channels[2], channels[1]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 2
        self.conv2 = nn.Sequential(
            BaseConv2d(channels[1] * 2, channels[1]),
            BaseConv2d(channels[1], channels[0]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 1
        self.conv1 = nn.Sequential(
            BaseConv2d(channels[0] * 2, channels[0]),
            BaseConv2d(channels[0], 3) # output channel 3
        )

        self.c1 = nn.Sequential(
            BaseConv2d(channels[4], channels[3], kernel_size=1, padding=0),
            nn.Conv2d(channels[3], channels[3], kernel_size=3, padding=1)
        )

        self.c2 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3], channels[2], kernel_size=1, padding=0),
            nn.Conv2d(channels[2], channels[2], kernel_size=3, padding=1)
        )

        self.c3 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2], channels[1],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1)
        )

        self.c4 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2] + channels[1], channels[0],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1)
        )

        # decoder out
        self.conv_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)
    #     self._initialize_weights()
    #
    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, (nn.Conv2d, nn.Linear)):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0.0)
    # [b 64 256 256] [b 128 128 128] [b 256 64 64] [b 512 32 32] [b 512 16 16] list from 5 conv layer output
    def forward(self, decoder_list: List[Tensor]) -> Tensor:
        # assert len(decoder_list) == 5

        # decoder layer 5
        decoder_map5_r = self.conv5(decoder_list[4][0])  # [b, 512, 32, 32]
        decoder_map5_d = self.conv5(decoder_list[4][1])  # [b, 512, 32, 32]

        # decoder layer 4

        short4_r =  decoder_list[3][0] # [b, 512, 32, 32]
        decoder_map4_input_r = torch.cat([decoder_map5_r, short4_r], dim=1) # [b, 1024, 32, 32]
        decoder_map4_r = self.conv4(decoder_map4_input_r)  # [b, 256, 64, 64]

        short4_d = decoder_list[3][1]  # [b, 512, 32, 32]
        decoder_map4_input_d = torch.cat([decoder_map5_d, short4_d], dim=1)  # [b, 1024, 32, 32]
        decoder_map4_d = self.conv4(decoder_map4_input_d)  # [b, 256, 64, 64]

        # decoder layer 3

        short3_r =  decoder_list[2][0] # [b, 256, 64, 64]
        decoder_map3_input_r = torch.cat([decoder_map4_r, short3_r], dim=1) # [b, 512, 64, 64]
        decoder_map3_r = self.conv3(decoder_map3_input_r)  # [b, 128, 128, 128]

        short3_d = decoder_list[2][1]  # [b, 256, 64, 64]
        decoder_map3_input_d = torch.cat([decoder_map4_d, short3_d], dim=1)  # [b, 512, 64, 64]
        decoder_map3_d = self.conv3(decoder_map3_input_d)  # [b, 128, 128, 128]

        # decoder layer 2

        short2_r = decoder_list[1][0] # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input_r = torch.cat([decoder_map3_r, short2_r], dim=1) # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2_r = self.conv2(decoder_map2_input_r)  # [b, 64, 256, 256]

        short2_d = decoder_list[1][1]  # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input_d = torch.cat([decoder_map3_d, short2_d], dim=1)  # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2_d = self.conv2(decoder_map2_input_d)  # [b, 64, 256, 256]
        # decoder layer 1

        short1_r = decoder_list[0][0] # [b, 64, 256, 256]
        decoder_map1_input_r = torch.cat([decoder_map2_r, short1_r], dim=1) # [b, 128, 256, 256]
        decoder_map1_r = self.conv1(decoder_map1_input_r)  # [b, 3, 256, 256]

        short1_d = decoder_list[0][1]  # [b, 64, 256, 256]
        decoder_map1_input_d = torch.cat([decoder_map2_d, short1_d], dim=1)  # [b, 128, 256, 256]
        decoder_map1_d = self.conv1(decoder_map1_input_d)  # [b, 3, 256, 256]

        # decoder out
        smap_r = self.conv_map(decoder_map1_r)  # [b, 1, 256, 256]
        smap_d = self.conv_map(decoder_map1_d)  # [b, 1, 256, 256]

        return smap_r, smap_d
# use separate decoding branches
class DDR_dualv2(nn.Module):
    """
    The implementation of Dense Decoding Reconstruction (DDR) structure.
    """

    def __init__(self, channels: List[int]) -> None:
        """
        Args:
            channels: It should a list which denotes the same channels
                      of encoder side outputs(skip connection features).
        """
        super(DDR_dualv2, self).__init__()

        # decoder layer 5
        self.conv5 = nn.Sequential(
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[3]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 4
        self.conv4 = nn.Sequential(
            BaseConv2d(channels[3] * 2, channels[3]),
            BaseConv2d(channels[3], channels[3]),
            BaseConv2d(channels[3], channels[2]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 3
        self.conv3 = nn.Sequential(
            BaseConv2d(channels[2] * 2, channels[2]),
            BaseConv2d(channels[2], channels[2]),
            BaseConv2d(channels[2], channels[1]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 2
        self.conv2 = nn.Sequential(
            BaseConv2d(channels[1] * 2, channels[1]),
            BaseConv2d(channels[1], channels[0]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 1
        self.conv1 = nn.Sequential(
            BaseConv2d(channels[0] * 2, channels[0]),
            BaseConv2d(channels[0], 3) # output channel 3
        )

        # self.c1 = nn.Sequential(
        #     BaseConv2d(channels[4], channels[3], kernel_size=1, padding=0),
        #     nn.Conv2d(channels[3], channels[3], kernel_size=3, padding=1)
        # )
        #
        # self.c2 = nn.Sequential(
        #     BaseConv2d(channels[4] + channels[3], channels[2], kernel_size=1, padding=0),
        #     nn.Conv2d(channels[2], channels[2], kernel_size=3, padding=1)
        # )
        #
        # self.c3 = nn.Sequential(
        #     BaseConv2d(channels[4] + channels[3] + channels[2], channels[1],
        #                kernel_size=1, padding=0),
        #     nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1)
        # )
        #
        # self.c4 = nn.Sequential(
        #     BaseConv2d(channels[4] + channels[3] + channels[2] + channels[1], channels[0],
        #                kernel_size=1, padding=0),
        #     nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1)
        # )

        # decoder out
        self.conv_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)

        # depth branch
        # decoder layer 5
        self.conv5_d = nn.Sequential(
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[3]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 4
        self.conv4_d = nn.Sequential(
            BaseConv2d(channels[3] * 2, channels[3]),
            BaseConv2d(channels[3], channels[3]),
            BaseConv2d(channels[3], channels[2]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 3
        self.conv3_d = nn.Sequential(
            BaseConv2d(channels[2] * 2, channels[2]),
            BaseConv2d(channels[2], channels[2]),
            BaseConv2d(channels[2], channels[1]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 2
        self.conv2_d = nn.Sequential(
            BaseConv2d(channels[1] * 2, channels[1]),
            BaseConv2d(channels[1], channels[0]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 1
        self.conv1_d = nn.Sequential(
            BaseConv2d(channels[0] * 2, channels[0]),
            BaseConv2d(channels[0], 3)  # output channel 3
        )

        # self.c1_d = nn.Sequential(
        #     BaseConv2d(channels[4], channels[3], kernel_size=1, padding=0),
        #     nn.Conv2d(channels[3], channels[3], kernel_size=3, padding=1)
        # )
        #
        # self.c2_d = nn.Sequential(
        #     BaseConv2d(channels[4] + channels[3], channels[2], kernel_size=1, padding=0),
        #     nn.Conv2d(channels[2], channels[2], kernel_size=3, padding=1)
        # )
        #
        # self.c3_d = nn.Sequential(
        #     BaseConv2d(channels[4] + channels[3] + channels[2], channels[1],
        #                kernel_size=1, padding=0),
        #     nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1)
        # )
        #
        # self.c4_d = nn.Sequential(
        #     BaseConv2d(channels[4] + channels[3] + channels[2] + channels[1], channels[0],
        #                kernel_size=1, padding=0),
        #     nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1)
        # )

        # decoder out
        self.conv_map_d = nn.Conv2d(3, 1, kernel_size=3, padding=1)
    #     self._initialize_weights()
    #
    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, (nn.Conv2d, nn.Linear)):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0.0)
    # [b 64 256 256] [b 128 128 128] [b 256 64 64] [b 512 32 32] [b 512 16 16] list from 5 conv layer output
    def forward(self, decoder_list: List[Tensor]) -> Tensor:
        # assert len(decoder_list) == 5

        # decoder layer 5
        decoder_map5_r = self.conv5(decoder_list[4][0])  # [b, 512, 32, 32]
        decoder_map5_d = self.conv5_d(decoder_list[4][1])  # [b, 512, 32, 32]

        # decoder layer 4

        short4_r =  decoder_list[3][0] # [b, 512, 32, 32]
        decoder_map4_input_r = torch.cat([decoder_map5_r, short4_r], dim=1) # [b, 1024, 32, 32]
        decoder_map4_r = self.conv4(decoder_map4_input_r)  # [b, 256, 64, 64]

        short4_d = decoder_list[3][1]  # [b, 512, 32, 32]
        decoder_map4_input_d = torch.cat([decoder_map5_d, short4_d], dim=1)  # [b, 1024, 32, 32]
        decoder_map4_d = self.conv4_d(decoder_map4_input_d)  # [b, 256, 64, 64]

        # decoder layer 3

        short3_r =  decoder_list[2][0] # [b, 256, 64, 64]
        decoder_map3_input_r = torch.cat([decoder_map4_r, short3_r], dim=1) # [b, 512, 64, 64]
        decoder_map3_r = self.conv3(decoder_map3_input_r)  # [b, 128, 128, 128]

        short3_d = decoder_list[2][1]  # [b, 256, 64, 64]
        decoder_map3_input_d = torch.cat([decoder_map4_d, short3_d], dim=1)  # [b, 512, 64, 64]
        decoder_map3_d = self.conv3_d(decoder_map3_input_d)  # [b, 128, 128, 128]

        # decoder layer 2

        short2_r = decoder_list[1][0] # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input_r = torch.cat([decoder_map3_r, short2_r], dim=1) # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2_r = self.conv2(decoder_map2_input_r)  # [b, 64, 256, 256]

        short2_d = decoder_list[1][1]  # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input_d = torch.cat([decoder_map3_d, short2_d], dim=1)  # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2_d = self.conv2_d(decoder_map2_input_d)  # [b, 64, 256, 256]
        # decoder layer 1

        short1_r = decoder_list[0][0] # [b, 64, 256, 256]
        decoder_map1_input_r = torch.cat([decoder_map2_r, short1_r], dim=1) # [b, 128, 256, 256]
        decoder_map1_r = self.conv1(decoder_map1_input_r)  # [b, 3, 256, 256]

        short1_d = decoder_list[0][1]  # [b, 64, 256, 256]
        decoder_map1_input_d = torch.cat([decoder_map2_d, short1_d], dim=1)  # [b, 128, 256, 256]
        decoder_map1_d = self.conv1_d(decoder_map1_input_d)  # [b, 3, 256, 256]

        # decoder out
        smap_r = self.conv_map(decoder_map1_r)  # [b, 1, 256, 256]
        smap_d = self.conv_map_d(decoder_map1_d)  # [b, 1, 256, 256]

        return smap_r, smap_d

class Saliency_feat_decoder(nn.Module):
    # resnet based encoder decoder
    def __init__(self, channel):
        super(Saliency_feat_decoder, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.clc_layer = self._make_pred_layer(Classifier_Module, [6, 12, 18, 24], [6, 12, 18, 24], 1, channel*5)

        self.upsample8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.upsample4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.racb54 = RCAB(channel * 2)
        self.racb543 = RCAB(channel * 3)
        self.racb5432 = RCAB(channel * 4)
        self.racb54321 = RCAB(channel * 5)
        self.conv54 = self._make_pred_layer(Classifier_Module, [6, 12, 18, 24], [6, 12, 18, 24], channel,
                                            2 * channel)

        self.conv543 = self._make_pred_layer(Classifier_Module, [6, 12, 18, 24], [6, 12, 18, 24], channel,
                                            3 * channel)
        self.conv5432 = self._make_pred_layer(Classifier_Module, [6, 12, 18, 24], [6, 12, 18, 24], channel,
                                             4 * channel)
        self.conv54321 = self._make_pred_layer(Classifier_Module, [6, 12, 18, 24], [6, 12, 18, 24], channel,
                                              5 * channel)

    def _make_pred_layer(self, block, dilation_series, padding_series, NoLabels, input_channel):
        return block(dilation_series, padding_series, NoLabels, input_channel)

    def forward(self, x1, x2, x3, x4, x5):
        # x5 = self.upsample2(x5)
        x54 = torch.cat((x5, x4), 1)
        x54 = self.racb54(x54)
        x54 = self.conv54(x54)
        x543 = torch.cat((self.upsample2(x5),self.upsample2(x54), x3), 1)
        x543 = self.racb543(x543)
        x543 = self.conv543(x543)
        x5432 = torch.cat((self.upsample4(x5),self.upsample4(x54),self.upsample2(x543), x2), 1)
        x5432 = self.racb5432(x5432)
        x5432 = self.conv5432(x5432)
        x54321 = torch.cat((self.upsample8(x5),self.upsample8(x54),self.upsample4(x543),self.upsample2(x5432), x1), 1)
        x54321 = self.racb54321(x54321)
        sal_init = self.upsample2(self.clc_layer(x54321))

        return sal_init



        # return [outputs]

# Decoder_hybrid
class DDR_hybrid(nn.Module):
    """
    The implementation of Dense Decoding Reconstruction (DDR) structure.
    """

    def __init__(self, channels: List[int]) -> None:
        """
        Args:
            channels: It should a list which denotes the same channels
                      of encoder side outputs(skip connection features).
        """
        super(DDR_hybrid, self).__init__()

        # decoder layer 5
        self.conv5 = nn.Sequential(
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[3]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 4
        self.conv4 = nn.Sequential(
            BaseConv2d(channels[3] * 2, channels[3]),
            BaseConv2d(channels[3], channels[3]),
            BaseConv2d(channels[3], channels[2]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 3
        self.conv3 = nn.Sequential(
            BaseConv2d(channels[2] * 2, channels[2]),
            BaseConv2d(channels[2], channels[2]),
            BaseConv2d(channels[2], channels[1]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 2
        self.conv2 = nn.Sequential(
            BaseConv2d(channels[1] * 2, channels[1]),
            BaseConv2d(channels[1], channels[0]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 1
        self.conv1 = nn.Sequential(
            BaseConv2d(channels[0] * 2, channels[0]),
            BaseConv2d(channels[0], 3) # output channel 3
        )

        self.c1 = nn.Sequential(
            BaseConv2d(channels[4], channels[3], kernel_size=1, padding=0),
            nn.Conv2d(channels[3], channels[3], kernel_size=3, padding=1)
        )

        self.c2 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3], channels[2], kernel_size=1, padding=0),
            nn.Conv2d(channels[2], channels[2], kernel_size=3, padding=1)
        )

        self.c3 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2], channels[1],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1)
        )

        self.c4 = nn.Sequential(
            BaseConv2d(channels[4] + channels[3] + channels[2] + channels[1], channels[0],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1)
        )

        # decoder out
        self.conv_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)
    #     self._initialize_weights()
    #
    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, (nn.Conv2d, nn.Linear)):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0.0)
    # [b 64 256 256] [b 128 128 128] [b 256 64 64] [b 512 32 32] [b 512 16 16] list from 5 conv layer output
    def forward(self, decoder_list: List[Tensor]) -> Tensor:
        # assert len(decoder_list) == 5

        # decoder layer 5
        decoder_map5 = self.conv5(decoder_list[4])  # [b, 512, 32, 32]
        # decoder_map5 = self.conv5(decoder_list[5] + decoder_list[4])  # [b, 512, 32, 32]

        # decoder layer 4
        semantic_block4 = self.c1(F.interpolate(decoder_list[4], scale_factor=2)) # [b, 512, 32, 32]
        assert semantic_block4.size() == decoder_list[3].size()
        short4 = torch.mul(semantic_block4, decoder_list[3]) + decoder_list[3] # [b, 512, 32, 32]
        decoder_map4_input = torch.cat([decoder_map5, short4], dim=1) # [b, 1024, 32, 32]
        decoder_map4 = self.conv4(decoder_map4_input)  # [b, 256, 64, 64]

        # decoder layer 3
        semantic_block3 = self.c2(
            torch.cat([F.interpolate(decoder_list[4], scale_factor=4),
                       F.interpolate(decoder_list[3], scale_factor=2)], dim=1)) # [b, 256, 64, 64]
        assert semantic_block3.size() == decoder_list[2].size()
        short3 = torch.mul(semantic_block3, decoder_list[2]) + decoder_list[2] # [b, 256, 64, 64]
        decoder_map3_input = torch.cat([decoder_map4, short3], dim=1) # [b, 512, 64, 64]
        decoder_map3 = self.conv3(decoder_map3_input)  # [b, 128, 128, 128]

        # decoder layer 2
        semantic_block2 = self.c3(
            torch.cat([F.interpolate(decoder_list[4], scale_factor=8),
                       F.interpolate(decoder_list[3], scale_factor=4),
                       F.interpolate(decoder_list[2], scale_factor=2)], dim=1)) # [b, 128, 128, 128]
        assert semantic_block2.size() == decoder_list[1].size()
        short2 = torch.mul(semantic_block2, decoder_list[1]) + decoder_list[1] # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input = torch.cat([decoder_map3, short2], dim=1) # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2 = self.conv2(decoder_map2_input)  # [b, 64, 256, 256]

        # decoder layer 1
        semantic_block1 = self.c4(
            torch.cat([F.interpolate(decoder_list[4], scale_factor=16),
                       F.interpolate(decoder_list[3], scale_factor=8),
                       F.interpolate(decoder_list[2], scale_factor=4),
                       F.interpolate(decoder_list[1], scale_factor=2)], dim=1)) # [b, 64, 256, 256]
        assert semantic_block1.size() == decoder_list[0].size()
        short1 = torch.mul(semantic_block1, decoder_list[0]) + decoder_list[0] # [b, 64, 256, 256]
        decoder_map1_input = torch.cat([decoder_map2, short1], dim=1) # [b, 128, 256, 256]
        decoder_map1 = self.conv1(decoder_map1_input)  # [b, 3, 256, 256]

        # decoder out
        smap = self.conv_map(decoder_map1)  # [b, 1, 256, 256]

        return smap

# Decoder_touch for swin + conv
class DDR_touch(nn.Module):
    """
    The implementation of Dense Decoding Reconstruction (DDR) structure.
    """

    def __init__(self, channels: List[int]) -> None:
        """
        Args:
            channels: It should a list which denotes the same channels
                      of encoder side outputs(skip connection features).
        """
        super(DDR_touch, self).__init__()
        # decoder layer touch
        self.conv_touch = nn.Sequential(
            BaseConv2d(channels[5], channels[5]),
            BaseConv2d(channels[5], channels[5]),
            BaseConv2d(channels[5], channels[4]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 5
        self.conv5 = nn.Sequential(
            BaseConv2d(channels[4]*2, channels[4]), # *2
            BaseConv2d(channels[4], channels[4]),
            BaseConv2d(channels[4], channels[3]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 4
        self.conv4 = nn.Sequential(
            BaseConv2d(channels[3] * 2, channels[3]),
            BaseConv2d(channels[3], channels[3]),
            BaseConv2d(channels[3], channels[2]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 3
        self.conv3 = nn.Sequential(
            BaseConv2d(channels[2] * 2, channels[2]),
            BaseConv2d(channels[2], channels[2]),
            BaseConv2d(channels[2], channels[1]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 2
        self.conv2 = nn.Sequential(
            BaseConv2d(channels[1] * 2, channels[1]),
            BaseConv2d(channels[1], channels[0]),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )

        # decoder layer 1
        self.conv1 = nn.Sequential(
            BaseConv2d(channels[0] * 2, channels[0]),
            BaseConv2d(channels[0], 3) # output channel 3
        )
        # semantic conv
        self.c_touch = nn.Sequential(
            BaseConv2d(channels[5], channels[4], kernel_size=1, padding=0),
            nn.Conv2d(channels[4], channels[4], kernel_size=3, padding=1)
        )

        self.c1 = nn.Sequential(
            BaseConv2d(channels[5] + channels[4], channels[3], kernel_size=1, padding=0),
            nn.Conv2d(channels[3], channels[3], kernel_size=3, padding=1)
        )

        self.c2 = nn.Sequential(
            BaseConv2d(channels[5] + channels[4] + channels[3], channels[2], kernel_size=1, padding=0),
            nn.Conv2d(channels[2], channels[2], kernel_size=3, padding=1)
        )

        self.c3 = nn.Sequential(
            BaseConv2d(channels[5] + channels[4] + channels[3] + channels[2], channels[1],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1)
        )

        self.c4 = nn.Sequential(
            BaseConv2d(channels[5] + channels[4] + channels[3] + channels[2] + channels[1], channels[0],
                       kernel_size=1, padding=0),
            nn.Conv2d(channels[0], channels[0], kernel_size=3, padding=1)
        )

        # decoder out
        self.conv_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)
    #     self._initialize_weights()
    #
    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, (nn.Conv2d, nn.Linear)):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0.0)
    # [b 64 256 256] [b 128 128 128] [b 256 64 64] [b 512 32 32] [b 512 16 16] list from 5 conv layer output
    def forward(self, decoder_list: List[Tensor]) -> Tensor:
        # assert len(decoder_list) == 5
        # decoder layer touch
        decoder_map_touch = self.conv_touch(decoder_list[5])  # [b, 512, 32, 32]

        # decoder layer 5
        # [b, 512, 32, 32]
        semantic_block5 = self.c_touch(F.interpolate(decoder_list[5], scale_factor=2))
        assert semantic_block5.size() == decoder_list[4].size()
        short5 = torch.mul(semantic_block5, decoder_list[4]) + decoder_list[4] # [2 512 14 14]
        decoder_map5_input = torch.cat([decoder_map_touch, short5], dim=1)
        decoder_map5 = self.conv5(decoder_map5_input)

        # decoder layer 4
        semantic_block4 = self.c1(
            torch.cat([F.interpolate(decoder_list[5], scale_factor=4),
                       F.interpolate(decoder_list[4], scale_factor=2)], dim=1)
            ) # [b, 512, 32, 32]
        assert semantic_block4.size() == decoder_list[3].size()
        short4 = torch.mul(semantic_block4, decoder_list[3]) + decoder_list[3] # [b, 512, 32, 32]
        decoder_map4_input = torch.cat([decoder_map5, short4], dim=1) # [b, 1024, 32, 32]
        decoder_map4 = self.conv4(decoder_map4_input)  # [b, 256, 64, 64]

        # decoder layer 3
        semantic_block3 = self.c2(
            torch.cat([F.interpolate(decoder_list[5], scale_factor=8),
                       F.interpolate(decoder_list[4], scale_factor=4),
                       F.interpolate(decoder_list[3], scale_factor=2)], dim=1)) # [b, 256, 64, 64]
        assert semantic_block3.size() == decoder_list[2].size()
        short3 = torch.mul(semantic_block3, decoder_list[2]) + decoder_list[2] # [b, 256, 64, 64]
        decoder_map3_input = torch.cat([decoder_map4, short3], dim=1) # [b, 512, 64, 64]
        decoder_map3 = self.conv3(decoder_map3_input)  # [b, 128, 128, 128]

        # decoder layer 2
        semantic_block2 = self.c3(
            torch.cat([F.interpolate(decoder_list[5], scale_factor=16),
                       F.interpolate(decoder_list[4], scale_factor=8),
                       F.interpolate(decoder_list[3], scale_factor=4),
                       F.interpolate(decoder_list[2], scale_factor=2)], dim=1)) # [b, 128, 128, 128]
        assert semantic_block2.size() == decoder_list[1].size()
        short2 = torch.mul(semantic_block2, decoder_list[1]) + decoder_list[1] # # [b, 128, 128, 128] like skip-connection
        decoder_map2_input = torch.cat([decoder_map3, short2], dim=1) # [b, 256, 128, 128]concate with ctx and conv
        decoder_map2 = self.conv2(decoder_map2_input)  # [b, 64, 256, 256]

        # decoder layer 1
        semantic_block1 = self.c4(
            torch.cat([F.interpolate(decoder_list[5], scale_factor=32),
                       F.interpolate(decoder_list[4], scale_factor=16),
                       F.interpolate(decoder_list[3], scale_factor=8),
                       F.interpolate(decoder_list[2], scale_factor=4),
                       F.interpolate(decoder_list[1], scale_factor=2)], dim=1)) # [b, 64, 256, 256]
        assert semantic_block1.size() == decoder_list[0].size()
        short1 = torch.mul(semantic_block1, decoder_list[0]) + decoder_list[0] # [b, 64, 256, 256]
        decoder_map1_input = torch.cat([decoder_map2, short1], dim=1) # [b, 128, 256, 256]
        decoder_map1 = self.conv1(decoder_map1_input)  # [b, 3, 256, 256]

        # decoder out
        smap = self.conv_map(decoder_map1)  # [b, 1, 256, 256]

        return smap


