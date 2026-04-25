"""modified from CDINet"""
import math
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F
import sys
from backbone.VGG import VGG16
from backbone.swin_encoder import SwinTransformer
from modules.EM import RDE, DSE
from networks.Transformer import Transformer, token_TransformerEncoder
# from modules.DDR import DDR, DDR_hybrid, DDR_touch, DDR_siamese, DDR_plain, DDR_dualv2
# from modules.DDR import Saliency_feat_decoder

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
def conv3x3(in_planes, out_planes, stride=1, has_bias=False):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=has_bias)

def conv3x3_bn_relu(in_planes, out_planes, stride=1):
    return nn.Sequential(
            conv3x3(in_planes, out_planes, stride),
            nn.BatchNorm2d(out_planes),
            nn.ReLU(inplace=True),
            )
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
## Channel Attention (CA) Layer
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1) # output size : 1x1
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
                nn.Sigmoid()
        )

    def forward(self, x): # [b, 32*2, w, h]
        y = self.avg_pool(x) # [b 64 1 1 ]
        y = self.conv_du(y)
        return x * y   # [b 64 w h] * [b 64 1 1]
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
    # [b, 32, 96, 96] 48 24 12 12
    def forward(self, x1, x2, x3, x4, x5):
        # x5 = self.upsample2(x5)
        x54 = torch.cat((x5, x4), 1)
        x54 = self.racb54(x54) # [b 64 12 12]
        x54 = self.conv54(x54) # [b 32 12 12]
        x543 = torch.cat((self.upsample2(x5),self.upsample2(x54), x3), 1) # [b 96 24 24]
        x543 = self.racb543(x543) # [b 96 24 24]
        x543 = self.conv543(x543) # [b 32 24 24]
        x5432 = torch.cat((self.upsample4(x5),self.upsample4(x54),self.upsample2(x543), x2), 1) # [b 32*4 48 48]
        x5432 = self.racb5432(x5432) # [b 32*4 48 48]
        x5432 = self.conv5432(x5432) # [b 32 48 48]
        x54321 = torch.cat((self.upsample8(x5),self.upsample8(x54),self.upsample4(x543),self.upsample2(x5432), x1), 1) # [b 32*5 96 96]
        x54321 = self.racb54321(x54321)  # [b 32*5 96 96]
        sal_init = self.upsample4(self.clc_layer(x54321)) # [b 1 96 96] --> # [b 1 384 384]

        return sal_init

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
class Saliency_dense_decoder(nn.Module):
    # resnet based encoder decoder
    def __init__(self, channel):
        super(Saliency_dense_decoder, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.clc_layer = self._make_pred_layer(Classifier_Module, [6, 12, 18, 24], [6, 12, 18, 24], 1, channel*2) # edge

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
        # short and res connect
        channels = [32, 32, 32, 32, 32]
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
        # edge
        self.up_edge = nn.Sequential(
            nn.UpsamplingBilinear2d(scale_factor=4),
            nn.Conv2d(32, 1, kernel_size=3, stride=1,
                      padding=1, bias=False)
        )
        self.conv160_32 = conv3x3_bn_relu(160, 32)
        self.relu = nn.ReLU(True)

    def _make_pred_layer(self, block, dilation_series, padding_series, NoLabels, input_channel):
        return block(dilation_series, padding_series, NoLabels, input_channel)
    # [b, 32, 96, 96] 48 24 12 12
    def forward(self, x1, x2, x3, x4, x5, edge_feature):
        # x5 = self.upsample2(x5)
        res5 = self.c1(x5)
        short5 = torch.mul(res5, x4) + x4
        x54 = torch.cat((short5, x4), 1)
        x54 = self.racb54(x54) # [b 64 12 12]
        x54 = self.conv54(x54) # [b 32 12 12] dense-connect = short-connect res-connect

        res4 = self.c2(
            torch.cat([F.interpolate(x5, scale_factor=2),
                       F.interpolate(x4, scale_factor=2)], dim=1))
        short4 = torch.mul(res4, x3) + x3
        x543 = torch.cat((short4,self.upsample2(x54), x3), 1) # [b 96 24 24]
        x543 = self.racb543(x543) # [b 96 24 24]
        x543 = self.conv543(x543) # [b 32 24 24]

        res3 = self.c3(
            torch.cat([F.interpolate(x5, scale_factor=4),
                       F.interpolate(x4, scale_factor=4),
                       F.interpolate(x3, scale_factor=2)], dim=1))
        short3 = torch.mul(res3, x2) + x2
        x5432 = torch.cat((short3,self.upsample4(x54),self.upsample2(x543), x2), 1) # [b 32*4 48 48]
        x5432 = self.racb5432(x5432) # [b 32*4 48 48]
        x5432 = self.conv5432(x5432) # [b 32 48 48]

        res2 = self.c4(
            torch.cat([F.interpolate(x5, scale_factor=8),
                       F.interpolate(x4, scale_factor=8),
                       F.interpolate(x3, scale_factor=4),
                       F.interpolate(x2, scale_factor=2)], dim=1))
        short2 = torch.mul(res2, x1) + x1
        x54321 = torch.cat((short2,self.upsample8(x54),self.upsample4(x543),self.upsample2(x5432), x1), 1) # [b 32*5 96 96]
        x54321 = self.racb54321(x54321)  # [b 32*5 96 96]
        end_sal = self.conv160_32(x54321) # [b 32 96 96]
        # edge map
        up_edge = self.up_edge(end_sal)
        # saliency map
        out = self.relu(torch.cat((end_sal, edge_feature), dim=1))
        out = self.upsample4(out)
        sal = self.clc_layer(out) # [b 1 96 96] --> # [b 1 384 384]

        return sal, up_edge

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x.sigmoid()

        # return [outputs]
class Edge_Module(nn.Module):
    def __init__(self, in_fea=[128, 256, 512], mid_fea=32):
        super(Edge_Module, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_fea[0], mid_fea, 1)
        self.conv4 = nn.Conv2d(in_fea[1], mid_fea, 1)
        self.conv5 = nn.Conv2d(in_fea[2], mid_fea, 1)
        self.conv5_2 = nn.Conv2d(mid_fea, mid_fea, 3, padding=1)
        self.conv5_4 = nn.Conv2d(mid_fea, mid_fea, 3, padding=1)
        self.conv5_5 = nn.Conv2d(mid_fea, mid_fea, 3, padding=1)
        self.up2 = nn.UpsamplingBilinear2d(scale_factor=2)
        self.classifer = nn.Conv2d(mid_fea * 3, 1, kernel_size=3, padding=1)
        self.rcab = RCAB(mid_fea * 3)

    def forward(self, x2, x4, x5):
        _, _, h, w = x2.size()
        edge2_fea = self.relu(self.conv2(x2))
        edge2 = self.relu(self.conv5_2(edge2_fea))
        edge4_fea = self.relu(self.conv4(x4))
        edge4 = self.relu(self.conv5_4(edge4_fea))
        edge5_fea = self.relu(self.conv5(x5))
        edge5 = self.relu(self.conv5_5(edge5_fea))

        edge4 = F.interpolate(edge4, size=(h, w), mode='bilinear', align_corners=True)
        edge5 = F.interpolate(edge5, size=(h, w), mode='bilinear', align_corners=True)

        edge = torch.cat([edge2, edge4, edge5], dim=1)
        edge = self.rcab(edge)
        edge = self.classifer(edge)
        return edge

# feature enhancement at encoder
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = max_out
        x = self.conv1(x)
        return self.sigmoid(x)

class fea_enhance(nn.Module):
    def __init__(self, infeature):
        super(fea_enhance, self).__init__()
        self.depth_channel_attention = ChannelAttention(infeature)
        self.rgb_channel_attention = ChannelAttention(infeature)
        self.rd_spatial_attention = SpatialAttention()
        self.rgb_spatial_attention = SpatialAttention()
        self.depth_spatial_attention = SpatialAttention()

    def forward(self,r,d):
        assert r.shape == d.shape,"rgb and depth should have same size"
        mul_fuse = r * d
        sa = self.rd_spatial_attention(mul_fuse) # [B 1 12 12]
        r_f = r * sa # [B 1024 12 12]
        d_f = d * sa
        r_ca = self.rgb_channel_attention(r_f) # [B 1024 1 1]
        d_ca = self.depth_channel_attention(d_f)

        r_out = r_f * r_ca # r_f * r_ca
        d_out = d_f * d_ca
        return r_out, d_out

class CDINet_Swin(nn.Module):

    def __init__(self) -> None:
        super(CDINet_Swin, self).__init__()

        # Two-stream backbone
        # self.vgg_r = VGG16()
        # self.vgg_d = VGG16()
        self.img_size = 384
        # rgb encoder
        self.trans_r = SwinTransformer(img_size=self.img_size,
                                       embed_dim=128,
                                       depths=[2,2,18,2],
                                       num_heads=[4,8,16,32],
                                       window_size=12)
        # load pretrained weights
        pretrained_dict = \
        torch.load('../../pretrained/swin_base_patch4_window12_384.pth')["model"]
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in self.trans_r.state_dict()}
        self.trans_r.load_state_dict(pretrained_dict)
        # depth encoder
        self.trans_d = SwinTransformer(img_size=self.img_size,
                                       embed_dim=128,
                                       depths=[2,2,18,2],
                                       num_heads=[4,8,16,32],
                                       window_size=12)
        # load pretrained weights
        pretrained_dict = \
            torch.load('../../pretrained/swin_base_patch4_window12_384.pth')["model"]
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in self.trans_d.state_dict()}
        self.trans_d.load_state_dict(pretrained_dict)

        # Number of channels per level for vgg16
        self.channels = [64, 128, 256, 512, 512]
        self.channel = 32


        # unifying feature dimension
        self.conv1 = BasicConv2d(in_planes=128*2, out_planes=self.channel, kernel_size=3, padding=1)
        self.conv2 = BasicConv2d(in_planes=256*2, out_planes=self.channel, kernel_size=3, padding=1)
        self.conv3 = BasicConv2d(in_planes=512*2, out_planes=self.channel, kernel_size=3, padding=1)
        self.conv4 = BasicConv2d(in_planes=1024*2, out_planes=self.channel, kernel_size=3, padding=1) # ca-sa att
        self.conv5 = BasicConv2d(in_planes=1024*2, out_planes=self.channel, kernel_size=3, padding=1)
        # self.conv_mid = BasicConv2d(in_planes=512, out_planes=self.channel, kernel_size=3, padding=1)
        # on edges
        self.edge_layer = Edge_Module()
        self.edge_feature = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            )

        # cmt1 = Transformer(embed_dim=64, depth=2, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        # cmt2 = Transformer(embed_dim=128, depth=1, num_heads=2, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt3 = Transformer(embed_dim=1024, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        cmt4 = Transformer(embed_dim=1024, depth=1, num_heads=4, mlp_ratio=3.).cuda()  # [384 4 6 3]
        act_layer = nn.GELU
        mlp3 = Mlp(in_features=2048, hidden_features=512, out_features=1, act_layer=act_layer, drop=0.1).cuda()
        mlp4 = Mlp(in_features=2048, hidden_features=512, out_features=1, act_layer=act_layer, drop=0.1).cuda()
        # sa3 = token_TransformerEncoder(embed_dim=512, depth=1, num_heads=4, mlp_ratio=3.).cuda()
        # sa4 = token_TransformerEncoder(embed_dim=1024, depth=1, num_heads=4, mlp_ratio=3.).cuda()
        self.cmt = [cmt3, cmt4]
        self.mlp = [mlp3, mlp4]
        # feature enhance
        self.fea_enhance0 = fea_enhance(128)
        self.fea_enhance1 = fea_enhance(256)
        self.fea_enhance2 = fea_enhance(512)
        self.fea_enhance3 = fea_enhance(1024)
        self.fea_enhance4 = fea_enhance(1024)

        # decoder
        # self.ddr = DDR_plain(self.channels)
        # channel_size = 32
        # self.decoder = Saliency_feat_decoder(self.channel)
        self.decoder = Saliency_dense_decoder(self.channel)

    def _make_pred_layer(self, block, dilation_series, padding_series, NoLabels, input_channel):
        return block(dilation_series, padding_series, NoLabels, input_channel)

    def cm_fusion_23(self, ind, x_in, depth_in):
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

    def cnn_to_trans(self, x_in):  # embedding from cnn to trans
        B, C, H, W = x_in.shape
        x_in = x_in.permute(0, 2, 3, 1).view(B, H * W, C)
        return x_in

    def trans_to_cnn(self, x_in):  # embedding from trans to cnn
        B, S, C = x_in.shape
        L = int(math.sqrt(S))
        x_in = x_in.permute(0, 2, 1).view(B, C, L, L)
        return x_in

    def cm_fusion(self, ind, x_in, depth_in): # [b 144 1028]
        # b, c, h, w = x_in.shape
        # x_ = x_in.view(b, h * w, c)  # [b, 49, 768]
        # depth_ = depth_in.view(b, h * w, c)  # [b 4096 256]
        x, x_depth = self.cmt[ind](x_in, depth_in)  # keep shape ind revised
        # x = x.view(b, c, h, w)
        # x_depth = x_depth.view(b, c, h, w)
        return x, x_depth

    def cm_alpha(self, ind, x_in, depth_in): # [b 144 1024]
        x_in = torch.mean(x_in, dim=1)
        depth_in = torch.mean(depth_in, dim=1)
        x_cm = torch.cat([x_in, depth_in], dim=1)
        alpha = self.mlp[ind](x_cm)
        return alpha

    # [1 3 256 256] [1 1 256 256]
    def forward(self, image: Tensor, depth: Tensor) -> Tensor:
        # Copy the depth map as three channels to fit backbone.
        depth = torch.cat((depth, depth, depth), dim=1)

        num_passed = 0
        decoder_list = []

        # step 0 for r 128 96----------------------------------
        r = self.trans_r.patch_embed(image)
        if self.trans_r.ape:
            r = r + self.trans_r.absolute_pos_embed
        r_0 = self.trans_r.pos_drop(r)
        rto_0 = self.trans_r.resize_feat(r_0, num_passed)
        # step 0 for d
        d = self.trans_d.patch_embed(depth)
        if self.trans_d.ape:
            d = d + self.trans_d.absolute_pos_embed
        d_0 = self.trans_d.pos_drop(d)
        dto_0 =self.trans_d.resize_feat(d_0, num_passed)
        # fea_enhance
        rto_0, dto_0 = self.fea_enhance0(rto_0, dto_0)
        # cm fusion for step 0
        to_dec0_add = rto_0 + dto_0
        to_dec0_mul = torch.mul(rto_0, dto_0)
        to_dec0 = torch.cat((to_dec0_add, to_dec0_mul), dim=1)
        to_dec0 = self.conv1(to_dec0)
        decoder_list.append(to_dec0)
        num_passed += 1
        # encoder layer 1 256 48--------------------------------------
        r_1 = self.trans_r.layers[0](r_0)
        d_1 = self.trans_d.layers[0](d_0)

        rto_1 = self.trans_r.resize_feat(r_1, num_passed)
        dto_1 = self.trans_d.resize_feat(d_1, num_passed)

        # fea_enhance
        rto_1, dto_1 = self.fea_enhance1(rto_1, dto_1)
        to_dec1_add = rto_1 + dto_1
        to_dec1_mul = torch.mul(rto_1, dto_1)
        to_dec1 = torch.cat((to_dec1_add, to_dec1_mul), dim=1)
        # to_dec1 = rto_1 + dto_1 + torch.mul(rto_1, dto_1)
        to_dec1 = self.conv2(to_dec1)
        decoder_list.append(to_dec1)
        num_passed += 1

        # encoder layer 2  512 24---------------------------------
        r_2 = self.trans_r.layers[1](r_1)
        d_2 = self.trans_d.layers[1](d_1)

        rto_2 = self.trans_r.resize_feat(r_2, num_passed)
        dto_2 = self.trans_d.resize_feat(d_2, num_passed)
        # fea_enhance
        rto_2, dto_2 = self.fea_enhance2(rto_2, dto_2)
        to_dec2_add = rto_2 + dto_2
        to_dec2_mul = torch.mul(rto_2, dto_2)
        to_dec2 = torch.cat((to_dec2_add, to_dec2_mul), dim=1)
        # to_dec2 = rto_2 + dto_2 + torch.mul(rto_2, dto_2)
        to_dec2 = self.conv3(to_dec2)
        decoder_list.append(to_dec2)
        num_passed += 1

        # encoder layer 3  1024 12----------------------------------
        r_3 = self.trans_r.layers[2](r_2)
        d_3 = self.trans_d.layers[2](d_2)

        # [b 12 12 1024] [b 1]
        # to_dec3 = rto_3 + dto_3 + torch.mul(rto_3, dto_3)
        r_3_cm, d_3_cm = self.cm_fusion(0, r_3, d_3)
        alpha3 = self.cm_alpha(0, r_3_cm, d_3_cm)
        rto_3 = self.trans_r.resize_feat(r_3_cm, num_passed)
        dto_3 = self.trans_d.resize_feat(d_3_cm, num_passed)
        # fea_enhance
        rto_3, dto_3 = self.fea_enhance3(rto_3, dto_3)
        # to_dec3_add = rto_3 + dto_3
        to_dec3_mul = torch.mul(rto_3, dto_3)
        to_dec3_add = torch.mul(rto_3,alpha3.unsqueeze(-1).unsqueeze(-1)) + \
               torch.mul(dto_3,(1-alpha3).unsqueeze(-1).unsqueeze(-1))
        to_dec3 = torch.cat((to_dec3_add, to_dec3_mul), dim=1)
        to_dec3 = self.conv4(to_dec3)
        decoder_list.append(to_dec3)
        num_passed += 1

        # encoder layer 4  1024 12----------------------------------
        r_4 = self.trans_r.layers[3](r_3_cm)
        d_4 = self.trans_d.layers[3](d_3_cm)
        # to_dec4 = rto_4 + dto_4 + torch.mul(rto_4, dto_4)
        r_4_cm, d_4_cm = self.cm_fusion(1, r_4, d_4) # [b 144 1024] [b 144 1024]
        alpha4 = self.cm_alpha(1, r_4_cm, d_4_cm)
        rto_4 = self.trans_r.resize_feat(r_4_cm, num_passed - 1)  # num_passed-1 for last append
        dto_4 = self.trans_d.resize_feat(d_4_cm, num_passed - 1)
        # fea_enhance
        rto_4, dto_4 = self.fea_enhance4(rto_4, dto_4)
        to_dec4_mul = torch.mul(rto_4, dto_4)
        to_dec4_add = torch.mul(rto_4, alpha4.unsqueeze(-1).unsqueeze(-1)) + \
               torch.mul(dto_4,(1 - alpha4).unsqueeze(-1).unsqueeze(-1))
        to_dec4 = torch.cat((to_dec4_add, to_dec4_mul), dim=1)
        to_dec4 = self.conv5(to_dec4)
        decoder_list.append(to_dec4)
        num_passed += 1

        # edge map----------------------------------------------
        edge_map = self.edge_layer(self.trans_to_cnn(r_0), self.trans_to_cnn(r_1), self.trans_to_cnn(r_2))
        edge_feature = self.edge_feature(edge_map) # skip feature to decoder
        decoder_list.append(edge_feature)

        smap, edge_map = self.decoder(*decoder_list) # [1 1 256 256]

        return smap, edge_map




if __name__ == '__main__':
    rgb = torch.randn([1, 3, 256, 256])
    depth = torch.randn([1, 1, 256, 256])
    model = CDINet()
    model(rgb, depth)
