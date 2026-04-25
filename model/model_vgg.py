"""modified from CDINet"""

import math
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from backbone.VGG import VGG16
from modules.EM import RDE, DSE
from networks.Transformer import Transformer, token_TransformerEncoder
from modules.DDR import DDR, DDR_hybrid, DDR_touch, DDR_siamese, DDR_plain, DDR_dualv2, Saliency_feat_decoder

class CDINet(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self) -> None:
        super(CDINet, self).__init__()

        # Two-stream backbone
        self.vgg_r = VGG16()
        self.vgg_d = VGG16()
        # Number of channels per level for vgg16
        self.channels = [64, 128, 256, 512, 512]

        # Enhancement modules in Encoder
        self.rde_layer1 = RDE(channel=self.channels[0])
        self.rde_layer2 = RDE(channel=self.channels[1])
        self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # transform layer
        self.conv_mid = nn.Conv2d(self.channels[4], self.channels[4], kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # decoder
        self.ddr = DDR(self.channels)
    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        depth = torch.cat((depth, depth, depth), dim=1)
        decoder_list = []

        # encoder layer 1
        conv1_vgg_r = self.vgg_r.conv1(image) # [1 64 256 256] output
        conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2 --> on modification , screen the depth info
        conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]
        decoder_list.append(conv2_vgg_d_in)
        conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r) # [1 128 128 128]
        conv2_vgg_d = self.vgg_d.conv2(conv2_vgg_d_in) # [1 128 128 128]

        # encoder layer 3
        conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        decoder_list.append(conv3_vgg_d_in)
        conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r) # [1 256 64 64]
        conv3_vgg_d = self.vgg_d.conv3(conv3_vgg_d_in) # [1 256 64 64]

        # encoder layer 4
        conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        decoder_list.append(conv4_vgg_r_in)
        conv4_vgg_r = self.vgg_r.conv4(conv4_vgg_r_in) # [1 512 32 32]
        conv4_vgg_d = self.vgg_d.conv4(conv4_vgg_d_in) # [1 512 32 32]

        # encoder layer 5
        conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        decoder_list.append(conv5_vgg_r_in)
        conv5_vgg_r = self.vgg_r.conv5(conv5_vgg_r_in) # [1 512 16 16 ]
        conv5_vgg_d = self.vgg_d.conv5(conv5_vgg_d_in) # [1 512 16 16 ]
        # fusion with rgb and depth
        conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # transform layer
        mid_feature = self.relu_mid(self.conv_mid(conv5_vgg_r_out)) # [1 512 16 16 ]
        decoder_list.append(mid_feature)

        # decoder
        smap = self.ddr(decoder_list) # [1 1 256 256]

        return smap
class CDINet_RGB(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self) -> None:
        super(CDINet_RGB, self).__init__()

        # Two-stream backbone
        self.vgg_r = VGG16()
        # self.vgg_d = VGG16()
        # Number of channels per level for vgg16
        self.channels = [64, 128, 256, 512, 512]

        # Enhancement modules in Encoder
        self.rde_layer1 = RDE(channel=self.channels[0])
        self.rde_layer2 = RDE(channel=self.channels[1])
        self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # transform layer
        self.conv_mid = nn.Conv2d(self.channels[4], self.channels[4], kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # decoder
        self.ddr = DDR(self.channels)
    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        # depth = torch.cat((depth, depth, depth), dim=1)
        decoder_list = []

        # encoder layer 1
        conv1_vgg_r = self.vgg_r.conv1(image) # [1 64 256 256] output
        # conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2 --> on modification , screen the depth info
        # conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]
        decoder_list.append(conv1_vgg_r)
        conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r) # [1 128 128 128]
        # conv2_vgg_d = self.vgg_d.conv2(conv2_vgg_d_in) # [1 128 128 128]

        # encoder layer 3
        # conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        decoder_list.append(conv2_vgg_r)
        conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r) # [1 256 64 64]
        # conv3_vgg_d = self.vgg_d.conv3(conv3_vgg_d_in) # [1 256 64 64]

        # encoder layer 4
        # conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        decoder_list.append(conv3_vgg_r)
        conv4_vgg_r = self.vgg_r.conv4(conv3_vgg_r) # [1 512 32 32]
        # conv4_vgg_d = self.vgg_d.conv4(conv4_vgg_d_in) # [1 512 32 32]

        # encoder layer 5
        # conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        decoder_list.append(conv4_vgg_r)
        conv5_vgg_r = self.vgg_r.conv5(conv4_vgg_r) # [1 512 16 16 ]
        # conv5_vgg_d = self.vgg_d.conv5(conv5_vgg_d_in) # [1 512 16 16 ]
        # fusion with rgb and depth
        # conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # transform layer
        mid_feature = self.relu_mid(self.conv_mid(conv5_vgg_r)) # [1 512 16 16 ]
        decoder_list.append(mid_feature)

        # decoder
        smap = self.ddr(decoder_list) # [1 1 256 256]

        return smap
class CDINet_Depth(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self) -> None:
        super(CDINet_Depth, self).__init__()

        # Two-stream backbone
        self.vgg_r = VGG16()
        # self.vgg_d = VGG16()
        # Number of channels per level for vgg16
        self.channels = [64, 128, 256, 512, 512]

        # Enhancement modules in Encoder
        self.rde_layer1 = RDE(channel=self.channels[0])
        self.rde_layer2 = RDE(channel=self.channels[1])
        self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # transform layer
        self.conv_mid = nn.Conv2d(self.channels[4], self.channels[4], kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # decoder
        self.ddr = DDR(self.channels)
    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        # depth = torch.cat((depth, depth, depth), dim=1)
        image = torch.cat((image, image, image), dim=1)
        decoder_list = []

        # encoder layer 1
        conv1_vgg_r = self.vgg_r.conv1(image) # [1 64 256 256] output
        # conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2 --> on modification , screen the depth info
        # conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]
        decoder_list.append(conv1_vgg_r)
        conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r) # [1 128 128 128]
        # conv2_vgg_d = self.vgg_d.conv2(conv2_vgg_d_in) # [1 128 128 128]

        # encoder layer 3
        # conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        decoder_list.append(conv2_vgg_r)
        conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r) # [1 256 64 64]
        # conv3_vgg_d = self.vgg_d.conv3(conv3_vgg_d_in) # [1 256 64 64]

        # encoder layer 4
        # conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        decoder_list.append(conv3_vgg_r)
        conv4_vgg_r = self.vgg_r.conv4(conv3_vgg_r) # [1 512 32 32]
        # conv4_vgg_d = self.vgg_d.conv4(conv4_vgg_d_in) # [1 512 32 32]

        # encoder layer 5
        # conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        decoder_list.append(conv4_vgg_r)
        conv5_vgg_r = self.vgg_r.conv5(conv4_vgg_r) # [1 512 16 16 ]
        # conv5_vgg_d = self.vgg_d.conv5(conv5_vgg_d_in) # [1 512 16 16 ]
        # fusion with rgb and depth
        # conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # transform layer
        mid_feature = self.relu_mid(self.conv_mid(conv5_vgg_r)) # [1 512 16 16 ]
        decoder_list.append(mid_feature)

        # decoder
        smap = self.ddr(decoder_list) # [1 1 256 256]

        return smap

# one decoder with fused features
class CDINet_Dual(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self) -> None:
        super(CDINet_Dual, self).__init__()

        # Two-stream backbone
        self.vgg_r = VGG16()
        self.vgg_d = VGG16()
        # Number of channels per level for vgg16
        self.channels = [64, 128, 256, 512, 512]

        # Enhancement modules in Encoder
        # self.rde_layer1 = RDE(channel=self.channels[0])
        # self.rde_layer2 = RDE(channel=self.channels[1])
        # self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        # self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        # self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # cmt1 = Transformer(embed_dim=64, depth=2, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        # cmt2 = Transformer(embed_dim=128, depth=1, num_heads=2, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt3 = Transformer(embed_dim=256, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt4 = Transformer(embed_dim=512, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        self.cmt = [cmt3, cmt4]

        # transform layer
        self.conv_mid = nn.Conv2d(self.channels[4], self.channels[4], kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # decoder
        self.ddr = DDR_plain(self.channels)

    def cm_fusion(self, ind, x_in, depth_in):
        b, c, h, w = x_in.shape
        # test on cmt
        # x = torch.randn([1, 49, 512]).cuda()
        # x_depth = torch.randn([1, 49, 512]).cuda()
        # x, x_depth = self.cmt[ind - 1](x, x_depth)
        x_ = x_in.view(b, h * w, c)   # [b, 49, 768]
        depth_ = depth_in.view(b, h * w, c) # [b 4096 256]
        x, x_depth = self.cmt[ind](x_, depth_)  # keep shape ind revised
        x = x.view(b,c,h,w)
        x_depth = x_depth.view(b,c,h,w)
        return x, x_depth

    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        depth = torch.cat((depth, depth, depth), dim=1)
        decoder_list = []

        # encoder layer 1  256
        conv1_vgg_r = self.vgg_r.conv1(image) # [1 64 256 256] output
        conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2  128
        # conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]
        decoder_list.append(conv1_vgg_r)
        conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r) # [1 128 128 128]
        conv2_vgg_d = self.vgg_d.conv2(conv1_vgg_d) # [1 128 128 128]
        # conv2_vgg_r_cm, conv2_vgg_d_cm = self.cm_fusion(1, conv2_vgg_r, conv2_vgg_d)
        # conv2_vgg_r += conv2_vgg_r_cm
        # conv2_vgg_d += conv2_vgg_d_cm

        # encoder layer 3  64
        # conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        decoder_list.append(conv2_vgg_r+conv2_vgg_d)
        conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r) # [1 256 64 64]
        conv3_vgg_d = self.vgg_d.conv3(conv2_vgg_d) # [1 256 64 64]
        conv3_vgg_r_cm, conv3_vgg_d_cm = self.cm_fusion(0, conv3_vgg_r, conv3_vgg_d)
        # conv3_vgg_r += conv3_vgg_r_cm
        # conv3_vgg_d += conv3_vgg_d_cm
        conv4_r_in = conv3_vgg_r + conv3_vgg_r_cm
        conv4_d_in = conv3_vgg_d + conv3_vgg_d_cm

        # encoder layer 4  32
        # conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        decoder_list.append(conv4_r_in+conv4_d_in)
        conv4_vgg_r = self.vgg_r.conv4(conv4_r_in) # [1 512 32 32]
        conv4_vgg_d = self.vgg_d.conv4(conv4_d_in) # [1 512 32 32]
        conv4_vgg_r_cm, conv4_vgg_d_cm = self.cm_fusion(1, conv4_vgg_r, conv4_vgg_d)
        # conv4_vgg_r += conv4_vgg_r_cm
        # conv4_vgg_d += conv4_vgg_d_cm
        conv5_r_in = conv4_vgg_r + conv4_vgg_r_cm
        conv5_d_in = conv4_vgg_d + conv4_vgg_d_cm

        # encoder layer 5  16
        # conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        decoder_list.append(conv5_r_in+conv5_d_in)
        conv5_vgg_r = self.vgg_r.conv5(conv5_r_in) # [1 512 16 16 ]
        conv5_vgg_d = self.vgg_d.conv5(conv5_d_in) # [1 512 16 16 ]

        # fusion with rgb and depth
        # conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # transform layer
        mid_feature = self.relu_mid(self.conv_mid(conv5_vgg_r+conv5_vgg_d)) # [1 512 16 16 ]
        decoder_list.append(mid_feature)

        # decoder
        smap = self.ddr(decoder_list) # [1 1 256 256]

        return smap
# shared Siamese decoder
class CDINet_Siamese(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self) -> None:
        super(CDINet_Siamese, self).__init__()

        # Two-stream backbone
        self.vgg_r = VGG16()
        self.vgg_d = VGG16()
        # Number of channels per level for vgg16
        self.channels = [64, 128, 256, 512, 512]

        # Enhancement modules in Encoder
        # self.rde_layer1 = RDE(channel=self.channels[0])
        # self.rde_layer2 = RDE(channel=self.channels[1])
        # self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        # self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        # self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # cmt1 = Transformer(embed_dim=64, depth=2, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        # cmt2 = Transformer(embed_dim=128, depth=1, num_heads=2, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt3 = Transformer(embed_dim=256, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt4 = Transformer(embed_dim=512, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        self.cmt = [cmt3, cmt4]

        # transform layer
        self.conv_mid = nn.Conv2d(self.channels[4], self.channels[4], kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # decoder
        # self.ddr = DDR_plain(self.channels)
        self.ddr = DDR_siamese(self.channels)
        # self.ddr = DDR_dualv2(self.channels)
        # channel_size = 32
        # self.ddr = Saliency_feat_decoder(channel_size)

    def cm_fusion(self, ind, x_in, depth_in):
        b, c, h, w = x_in.shape
        # test on cmt
        # x = torch.randn([1, 49, 512]).cuda()
        # x_depth = torch.randn([1, 49, 512]).cuda()
        # x, x_depth = self.cmt[ind - 1](x, x_depth)
        x_ = x_in.view(b, h * w, c)   # [b, 49, 768]
        depth_ = depth_in.view(b, h * w, c) # [b 4096 256]
        x, x_depth = self.cmt[ind](x_, depth_)  # keep shape ind revised
        x = x.view(b,c,h,w)
        x_depth = x_depth.view(b,c,h,w)
        return x, x_depth

    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        depth = torch.cat((depth, depth, depth), dim=1)
        decoder_list = []

        # encoder layer 1  256
        conv1_vgg_r = self.vgg_r.conv1(image) # [1 64 256 256] output
        conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2  128
        # conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]
        decoder_list.append((conv1_vgg_r, conv1_vgg_d))
        conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r) # [1 128 128 128]
        conv2_vgg_d = self.vgg_d.conv2(conv1_vgg_d) # [1 128 128 128]
        # conv2_vgg_r_cm, conv2_vgg_d_cm = self.cm_fusion(1, conv2_vgg_r, conv2_vgg_d)
        # conv2_vgg_r += conv2_vgg_r_cm
        # conv2_vgg_d += conv2_vgg_d_cm

        # encoder layer 3  64
        # conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        decoder_list.append((conv2_vgg_r,conv2_vgg_d))
        conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r) # [1 256 64 64]
        conv3_vgg_d = self.vgg_d.conv3(conv2_vgg_d) # [1 256 64 64]
        conv3_vgg_r_cm, conv3_vgg_d_cm = self.cm_fusion(0, conv3_vgg_r, conv3_vgg_d)
        # conv3_vgg_r += conv3_vgg_r_cm
        # conv3_vgg_d += conv3_vgg_d_cm
        conv4_r_in = conv3_vgg_r + conv3_vgg_r_cm
        conv4_d_in = conv3_vgg_d + conv3_vgg_d_cm

        # encoder layer 4  32
        # conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        decoder_list.append((conv4_r_in,conv4_d_in))
        conv4_vgg_r = self.vgg_r.conv4(conv4_r_in) # [1 512 32 32]
        conv4_vgg_d = self.vgg_d.conv4(conv4_d_in) # [1 512 32 32]
        conv4_vgg_r_cm, conv4_vgg_d_cm = self.cm_fusion(1, conv4_vgg_r, conv4_vgg_d)
        # conv4_vgg_r += conv4_vgg_r_cm
        # conv4_vgg_d += conv4_vgg_d_cm
        conv5_r_in = conv4_vgg_r + conv4_vgg_r_cm
        conv5_d_in = conv4_vgg_d + conv4_vgg_d_cm

        # encoder layer 5  16
        # conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        decoder_list.append((conv5_r_in,conv5_d_in))
        conv5_vgg_r = self.vgg_r.conv5(conv5_r_in) # [1 512 16 16 ]
        conv5_vgg_d = self.vgg_d.conv5(conv5_d_in) # [1 512 16 16 ]

        # fusion with rgb and depth
        # conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # transform layer
        mid_feature_r = self.relu_mid(self.conv_mid(conv5_vgg_r)) # [1 512 16 16 ]
        mid_feature_d = self.relu_mid(self.conv_mid(conv5_vgg_d)) # [1 512 16 16 ]
        decoder_list.append((mid_feature_r, mid_feature_d))

        # decoder
        smap = self.ddr(decoder_list) # [1 1 256 256]

        return smap

# dependency for dualv2
class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv_bn = nn.Sequential(
            nn.Conv2d(in_planes, out_planes,
                      kernel_size=kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_planes)
        )

    def forward(self, x):
        x = self.conv_bn(x)
        return x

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

class CDINet_DualV2(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self) -> None:
        super(CDINet_DualV2, self).__init__()

        # Two-stream backbone
        self.vgg_r = VGG16()
        self.vgg_d = VGG16()
        # Number of channels per level for vgg16
        self.channels = [64, 128, 256, 512, 512]
        self.channel = 32

        # Enhancement modules in Encoder
        # self.rde_layer1 = RDE(channel=self.channels[0])
        # self.rde_layer2 = RDE(channel=self.channels[1])
        # self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        # self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        # self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # unifying feature dimension

        self.conv2 = BasicConv2d(in_planes=64, out_planes=self.channel, kernel_size=3, padding=1)
        self.conv3 = BasicConv2d(in_planes=128, out_planes=self.channel, kernel_size=3, padding=1)
        self.conv4 = BasicConv2d(in_planes=512, out_planes=self.channel, kernel_size=3, padding=1) # ca-sa att
        self.conv5 = BasicConv2d(in_planes=1024, out_planes=self.channel, kernel_size=3, padding=1)
        self.conv_mid = BasicConv2d(in_planes=512, out_planes=self.channel, kernel_size=3, padding=1)

        # self.conv1 = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], self.channel, 64)

        # self.conv5_d = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], self.channel, 2048)
        # self.conv4_d = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], self.channel, 2048)
        # self.conv3_d = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], self.channel, 1024)
        # self.conv2_d = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], self.channel, 512)
        # self.conv1_d = self._make_pred_layer(Classifier_Module, [3, 6, 12, 18], [3, 6, 12, 18], self.channel, 256)

        # cmt1 = Transformer(embed_dim=64, depth=2, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        # cmt2 = Transformer(embed_dim=128, depth=1, num_heads=2, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt3 = Transformer(embed_dim=256, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt4 = Transformer(embed_dim=512, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        sa3 = token_TransformerEncoder(embed_dim=512, depth=1, num_heads=4, mlp_ratio=3.).cuda()
        sa4 = token_TransformerEncoder(embed_dim=1024, depth=1, num_heads=4, mlp_ratio=3.).cuda()
        self.cmt = [cmt3, cmt4]
        self.sa = [sa3, sa4]

        # transform layer
        self.conv_touch = nn.Conv2d(self.channel, self.channel, kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # decoder
        # self.ddr = DDR_plain(self.channels)
        # channel_size = 32
        self.ddr = Saliency_feat_decoder(self.channel)

    def _make_pred_layer(self, block, dilation_series, padding_series, NoLabels, input_channel):
        return block(dilation_series, padding_series, NoLabels, input_channel)

    def cm_fusion(self, ind, x_in, depth_in):
        b, c, h, w = x_in.shape
        x_ = x_in.view(b, h * w, c)   # [b, 49, 768]
        depth_ = depth_in.view(b, h * w, c) # [b 4096 256]
        x, x_depth = self.cmt[ind](x_, depth_)  # keep shape ind revised
        x_combine = torch.cat([x, x_depth], dim = 2)
        x_combine = self.sa[ind](x_combine)
        x = x.view(b,c,h,w)
        x_depth = x_depth.view(b,c,h,w)
        x_combine = x_combine.view(b,-1,h,w)
        return x, x_depth, x_combine

    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        depth = torch.cat((depth, depth, depth), dim=1)
        decoder_list = []

        # encoder layer 1  256
        conv1_vgg_r = self.vgg_r.conv1(image) # [1 64 256 256] output
        conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2  128
        # conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]

        # plus and dot fusion
        to_dec2 = conv1_vgg_r + conv1_vgg_d + torch.mul(conv1_vgg_r, conv1_vgg_d)
        to_dec2 = self.conv2(to_dec2)
        # decoder_list.append(to_dec2) # dim 224
        conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r) # [1 128 128 128]
        conv2_vgg_d = self.vgg_d.conv2(conv1_vgg_d) # [1 128 128 128]
        # conv2_vgg_r_cm, conv2_vgg_d_cm = self.cm_fusion(1, conv2_vgg_r, conv2_vgg_d)
        # conv2_vgg_r += conv2_vgg_r_cm
        # conv2_vgg_d += conv2_vgg_d_cm

        # encoder layer 3  64
        # conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        to_dec3 = conv2_vgg_r + conv2_vgg_d + torch.mul(conv2_vgg_r, conv2_vgg_d)
        to_dec3 = self.conv3(to_dec3)
        decoder_list.append(to_dec3)
        conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r) # [1 256 64 64]
        conv3_vgg_d = self.vgg_d.conv3(conv2_vgg_d) # [1 256 64 64]
        conv3_vgg_r_cm, conv3_vgg_d_cm, to_dec4 = self.cm_fusion(0, conv3_vgg_r, conv3_vgg_d)

        conv4_r_in = conv3_vgg_r + conv3_vgg_r_cm
        conv4_d_in = conv3_vgg_d + conv3_vgg_d_cm # return cm feature back to encoding

        # encoder layer 4  32
        # conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        # to_dec4 = conv4_r_in + conv4_d_in + torch.mul(conv4_r_in, conv4_d_in)
        to_dec4 = self.conv4(to_dec4)
        decoder_list.append(to_dec4)
        conv4_vgg_r = self.vgg_r.conv4(conv4_r_in) # [1 512 32 32]
        conv4_vgg_d = self.vgg_d.conv4(conv4_d_in) # [1 512 32 32]
        conv4_vgg_r_cm, conv4_vgg_d_cm, to_dec5 = self.cm_fusion(1, conv4_vgg_r, conv4_vgg_d)

        conv5_r_in = conv4_vgg_r + conv4_vgg_r_cm
        conv5_d_in = conv4_vgg_d + conv4_vgg_d_cm

        # encoder layer 5  16
        # conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        # to_dec5 = conv5_r_in + conv5_d_in + torch.mul(conv5_r_in, conv5_d_in)
        to_dec5 = self.conv5(to_dec5)
        decoder_list.append(to_dec5)
        conv5_vgg_r = self.vgg_r.conv5(conv5_r_in) # [1 512 16 16 ]
        conv5_vgg_d = self.vgg_d.conv5(conv5_d_in) # [1 512 16 16 ]

        # fusion with rgb and depth
        # conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # transform layer
        to_mid = conv5_vgg_r + conv5_vgg_d + torch.mul(conv5_vgg_r, conv5_vgg_d)
        to_mid = self.conv_mid(to_mid) # [1 512 16 16 ]
        decoder_list.append(to_mid)
        # touch layer
        mid_feature = self.relu_mid(self.conv_touch(to_mid)) # [1 512 16 16 ]
        decoder_list.append(mid_feature)

        # decoder
        smap = self.ddr(*decoder_list) # [1 1 256 256]

        return smap
# swin + conv encoder
class SwimConv(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self, config) -> None:
        super(SwimConv, self).__init__()

        # Two-stream backbone
        self.vgg_r = VGG16()
        # self.vgg_d = VGG16()
        self.vgg_d = ViT_seg(config)
        # Number of channels per level for vgg16
        # self.channels = [64, 128, 256, 512, 512]
        self.channels = [64, 128, 256, 512, 512, 512] # extend with touch layer

        # Enhancement modules in Encoder
        self.rde_layer1 = RDE(channel=self.channels[0])
        self.rde_layer2 = RDE(channel=self.channels[1])
        self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # transform layer
        # self.conv_mid = nn.Conv2d(self.channels[4], self.channels[4], kernel_size=3, padding=1)
        self.conv_mid = nn.Conv2d(self.channels[5], self.channels[5], kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # touch layer for conv side
        touch = nn.Sequential()
        touch.add_module('pool4', nn.AvgPool2d(2, stride=2))
        touch.add_module('conv5_1', nn.Conv2d(512, 512, 3, 1, 1))
        touch.add_module('relu5_1', nn.ReLU())
        touch.add_module('conv5_2', nn.Conv2d(512, 512, 3, 1, 1))
        touch.add_module('relu5_2', nn.ReLU())
        touch.add_module('conv5_3', nn.Conv2d(512, 512, 3, 1, 1))
        touch.add_module('relu5_3', nn.ReLU())
        self.conv_touch = touch

        # decoder
        # self.ddr = DDR(self.channels)
        # self.ddr = DDR_hybrid(self.channels)
        self.ddr = DDR_touch(self.channels)
        # conv_fusion
        self.conv_fusion_c3 = nn.Conv2d(256+96, 256, kernel_size=3, padding=1)
        self.conv_fusion_c4 = nn.Conv2d(512+192, 512, kernel_size=3, padding=1)
        self.conv_fusion_c5 = nn.Conv2d(512+384, 512, kernel_size=3, padding=1)
        self.conv_fusion_ctouch = nn.Conv2d(512+768, 512, kernel_size=3, padding=1)

    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        # depth = torch.cat((depth, depth, depth), dim=1)

        decoder_list = []

        # encoder layer 1
        conv1_vgg_r = self.vgg_r.conv1(image)  # [1 64 256 256] output
        # conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2 --> on modification , screen the depth info
        # conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]
        decoder_list.append(conv1_vgg_r)
        conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r)  # [1 128 128 128]
        # conv2_vgg_d = self.vgg_d.conv2(conv2_vgg_d_in) # [1 128 128 128]

        # encoder layer 3
        # conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        decoder_list.append(conv2_vgg_r)
        conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r)  # [1 256 64 64]

        # conv3_vgg_d = self.vgg_d.conv3(conv3_vgg_d_in) # [1 256 64 64]
        # cnn features shape = transformer
        # forward depth branch and make fusion
        depth_final, depth_feature = self.vgg_d(depth) # [2 3136 96]
        b, _, c = depth_feature[0].shape
        depth_feature_l3 = depth_feature[0].view(b, c, 56, 56) # set feature size as 56x56
        # conv3_vgg_r = conv3_vgg_r + depth_feature
        conv3_vgg_r = torch.cat([conv3_vgg_r, depth_feature_l3], dim=1) # [2 352 56 56] for 224 image
        conv3_vgg_r = self.conv_fusion_c3(conv3_vgg_r) # map dim back to 256

        # encoder layer 4
        # conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        decoder_list.append(conv3_vgg_r)
        conv4_vgg_r = self.vgg_r.conv4(conv3_vgg_r)  # [1 512 32 32]
        # fuse depth
        b, _, c = depth_feature[1].shape
        depth_feature_l4 = depth_feature[1].view(b, c, 28, 28)
        conv4_vgg_r = torch.cat([conv4_vgg_r, depth_feature_l4], dim=1)  # [2 352 56 56] for 224 image
        conv4_vgg_r = self.conv_fusion_c4(conv4_vgg_r)  # map dim back to 512


        # encoder layer 5
        # conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        decoder_list.append(conv4_vgg_r)
        conv5_vgg_r = self.vgg_r.conv5(conv4_vgg_r)  # [1 512 16 16 ]
        # fuse depth
        b, _, c = depth_feature[2].shape
        depth_feature_l5 = depth_feature[2].view(b, c, 14, 14)
        conv5_vgg_r = torch.cat([conv5_vgg_r, depth_feature_l5], dim=1)  # [2 352 56 56] for 224 image
        conv5_vgg_r = self.conv_fusion_c5(conv5_vgg_r)

        # conv5_vgg_d = self.vgg_d.conv5(conv5_vgg_d_in) # [1 512 16 16 ]
        # fusion with rgb and depth
        # conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # touch layer
        decoder_list.append(conv5_vgg_r)
        conv_touch_r = self.conv_touch(conv5_vgg_r)
        # fuse depth
        b, _, c = depth_feature[3].shape
        depth_feature_touch = depth_feature[3].view(b, c, 7, 7)
        conv_touch_r = torch.cat([conv_touch_r, depth_feature_touch], dim=1)  # [2 352 56 56] for 224 image
        conv_touch_r = self.conv_fusion_ctouch(conv_touch_r)


        # transform layer
        mid_feature = self.relu_mid(self.conv_mid(conv_touch_r))  # [1 512 16 16 ]
        decoder_list.append(mid_feature)

        # skip connect with depth info
        # decoder_list.append(depth_feature)

        # decoder
        smap = self.ddr(decoder_list)  # [1 1 256 256]

        return smap
# dual swin encoder
class SwimDual(nn.Module):
    """
    The implementation of "Cross-modality Discrepant Interaction Network
    for RGB-D Salient Object Detection".
    """

    def __init__(self, config) -> None:
        super(SwimDual, self).__init__()

        # Two-stream backbone
        # self.vgg_r = VGG16()
        self.vgg_r = ViT_seg(config)
        # self.vgg_d = VGG16()
        self.vgg_d = ViT_seg(config)
        # Number of channels per level for vgg16
        # self.channels = [64, 128, 256, 512, 512]
        self.channels = [64, 128, 256, 512, 512, 512] # extend with touch layer

        # Enhancement modules in Encoder
        self.rde_layer1 = RDE(channel=self.channels[0])
        self.rde_layer2 = RDE(channel=self.channels[1])
        self.dse_layer3 = DSE(channel=self.channels[2], ratio=4)
        self.dse_layer4 = DSE(channel=self.channels[3], ratio=4)
        self.dse_layer5 = DSE(channel=self.channels[4], ratio=4)

        # transform layer
        # self.conv_mid = nn.Conv2d(self.channels[4], self.channels[4], kernel_size=3, padding=1)
        self.conv_mid = nn.Conv2d(self.channels[5], self.channels[5], kernel_size=3, padding=1)
        self.relu_mid = nn.ReLU(inplace=True)

        # touch layer for conv side
        touch = nn.Sequential()
        touch.add_module('pool4', nn.AvgPool2d(2, stride=2))
        touch.add_module('conv5_1', nn.Conv2d(512, 512, 3, 1, 1))
        touch.add_module('relu5_1', nn.ReLU())
        touch.add_module('conv5_2', nn.Conv2d(512, 512, 3, 1, 1))
        touch.add_module('relu5_2', nn.ReLU())
        touch.add_module('conv5_3', nn.Conv2d(512, 512, 3, 1, 1))
        touch.add_module('relu5_3', nn.ReLU())
        self.conv_touch = touch

        # decoder
        # self.ddr = DDR(self.channels)        # conv
        # self.ddr = DDR_hybrid(self.channels) # swimconv
        # self.ddr = DDR_touch(self.channels)  # swimdual
        self.ddr = DDR_dual(self.channels)
        # conv_fusion 256 512 512 512
        self.conv_fusion_c3 = nn.Conv2d(96+96, 256, kernel_size=3, padding=1)
        self.conv_fusion_c4 = nn.Conv2d(192+192, 512, kernel_size=3, padding=1)
        self.conv_fusion_c5 = nn.Conv2d(384+384, 512, kernel_size=3, padding=1)
        self.conv_fusion_ctouch = nn.Conv2d(768+768, 512, kernel_size=3, padding=1)

    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        """
        Args:
            image: The input of RGB images, three channels.
            depth: The input of Depth images, single channels.

        Returns: The final saliency maps.

        """
        # Copy the depth map as three channels to fit backbone.
        # depth = torch.cat((depth, depth, depth), dim=1)

        decoder_list = []

        # encoder layer 1
        # conv1_vgg_r = self.vgg_r.conv1(image)  # [1 64 256 256] output
        # conv1_vgg_d = self.vgg_d.conv1(depth) # [1 64 256 256]

        # encoder layer 2 --> on modification , screen the depth info
        # conv2_vgg_d_in = self.rde_layer1(conv1_vgg_r, conv1_vgg_d) # [1 64 256 256]
        # decoder_list.append(conv1_vgg_r)
        # conv2_vgg_r = self.vgg_r.conv2(conv1_vgg_r)  # [1 128 128 128]
        # conv2_vgg_d = self.vgg_d.conv2(conv2_vgg_d_in) # [1 128 128 128]

        # encoder layer 3
        # conv3_vgg_d_in = self.rde_layer2(conv2_vgg_r, conv2_vgg_d) # [1 128 128 128]
        # decoder_list.append(conv2_vgg_r)
        # conv3_vgg_r = self.vgg_r.conv3(conv2_vgg_r)  # [1 256 64 64]

        # conv3_vgg_d = self.vgg_d.conv3(conv3_vgg_d_in) # [1 256 64 64]
        # cnn features shape = transformer
        # forward depth branch and make fusion

        rgb_final, rgb_feature = self.vgg_r(depth)  # [2 3136 96]
        b, _, c = rgb_feature[0].shape
        rgb_feature_l3 = rgb_feature[0].view(b, c, 56, 56)  # set feature size as 56x56

        depth_final, depth_feature = self.vgg_d(depth) # [2 3136 96]
        b, _, c = depth_feature[0].shape
        depth_feature_l3 = depth_feature[0].view(b, c, 56, 56) # set feature size as 56x56

        # conv3_vgg_r = conv3_vgg_r + depth_feature
        conv3_vgg_r = torch.cat([rgb_feature_l3, depth_feature_l3], dim=1) # [2 352 56 56] for 224 image
        conv3_vgg_r = self.conv_fusion_c3(conv3_vgg_r) # map dim back to 256

        # encoder layer 4
        # conv4_vgg_r_in, conv4_vgg_d_in = self.dse_layer3(conv3_vgg_r, conv3_vgg_d) # [1 256 64 64]  [1 256 64 64]
        decoder_list.append(conv3_vgg_r)
        # conv4_vgg_r = self.vgg_r.conv4(conv3_vgg_r)  # [1 512 32 32]
        b, _, c = rgb_feature[1].shape
        rgb_feature_l4 = rgb_feature[1].view(b, c, 28, 28)
        # fuse depth
        b, _, c = depth_feature[1].shape
        depth_feature_l4 = depth_feature[1].view(b, c, 28, 28)
        conv4_vgg_r = torch.cat([rgb_feature_l4, depth_feature_l4], dim=1)  # [2 352 56 56] for 224 image

        conv4_vgg_r = self.conv_fusion_c4(conv4_vgg_r)  # map dim back to 512

        # encoder layer 5
        # conv5_vgg_r_in, conv5_vgg_d_in = self.dse_layer4(conv4_vgg_r, conv4_vgg_d) # [1 512 32 32] [1 512 32 32]
        decoder_list.append(conv4_vgg_r)
        b, _, c = rgb_feature[2].shape
        rgb_feature_l5 = rgb_feature[2].view(b, c, 14, 14)
        # conv5_vgg_r = self.vgg_r.conv5(conv4_vgg_r)  # [1 512 16 16 ]

        # fuse depth
        b, _, c = depth_feature[2].shape
        depth_feature_l5 = depth_feature[2].view(b, c, 14, 14)
        conv5_vgg_r = torch.cat([rgb_feature_l5, depth_feature_l5], dim=1)  # [2 352 56 56] for 224 image
        conv5_vgg_r = self.conv_fusion_c5(conv5_vgg_r)

        # conv5_vgg_d = self.vgg_d.conv5(conv5_vgg_d_in) # [1 512 16 16 ]
        # fusion with rgb and depth
        # conv5_vgg_r_out, conv5_vgg_d_out = self.dse_layer5(conv5_vgg_r, conv5_vgg_d) # [1 512 16 16 ]

        # touch layer
        decoder_list.append(conv5_vgg_r)
        # conv_touch_r = self.conv_touch(conv5_vgg_r)
        b, _, c = rgb_feature[3].shape
        rgb_feature_touch = rgb_feature[3].view(b, c, 7, 7)
        # fuse depth
        b, _, c = depth_feature[3].shape
        depth_feature_touch = depth_feature[3].view(b, c, 7, 7)
        conv_touch_r = torch.cat([rgb_feature_touch, depth_feature_touch], dim=1)  # [2 352 56 56] for 224 image
        conv_touch_r = self.conv_fusion_ctouch(conv_touch_r)


        # transform layer
        mid_feature = self.relu_mid(self.conv_mid(conv_touch_r))  # [1 512 16 16 ]
        decoder_list.append(mid_feature)

        # skip connect with depth info
        # decoder_list.append(depth_feature)

        # decoder
        smap = self.ddr(decoder_list)  # [1 1 256 256]

        return smap

if __name__ == '__main__':
    rgb = torch.randn([1, 3, 256, 256])
    depth = torch.randn([1, 1, 256, 256])
    model = CDINet()
    model(rgb, depth)
