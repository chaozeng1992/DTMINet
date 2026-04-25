#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""modified from CDINet"""

import os
import cv2
import torch
import time
import numpy as np
import torch.nn.functional as F

from model.model_vgg import CDINet, CDINet_RGB, SwimConv, CDINet_Depth, CDINet_Dual, CDINet_DualV2, CDINet_Siamese
from model.model_swin import CDINet_Swin
from setting.dataLoader import test_dataset
from setting.options import opt
from config import get_config


os.environ["CUDA_VISIBLE_DEVICES"] = '0'

print('load model...')
gpu_num = torch.cuda.device_count()


if True:
    print("Use Single GPU-", opt.gpu_id)
    # model = CDINet()
    # model = CDINet_RGB()
    # model = CDINet_Depth()
    # model = CDINet_Dual()
    # model = CDINet_DualUnet()
    # model = CDINet_DualV2()
    # model = CDINet_Siamese()
    model = CDINet_Swin()
print("load pth file from {}".format(opt.test_model))
model.load_state_dict(torch.load(opt.test_model), False)

model.cuda()
model.eval()

# test_datasets = ['DUT', 'NJU2K', 'NLPR', 'STEREO', 'SSD', 'LFSD', 'RGBD135', 'SIP']
test_datasets = ['NJU2K']
dataset_path = opt.test_path
for dataset in test_datasets:
    print("Testing {} ...".format(dataset))
    save_path = 'saliency_maps/' + dataset + '/'
    save_path_edge = 'saliency_maps/' + dataset + '/' + 'edge' + '/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if not os.path.exists(save_path_edge):
        os.makedirs(save_path_edge)
    image_root = dataset_path + dataset + '/RGB/'
    depth_root = dataset_path + dataset + '/depth/'
    gt_root = dataset_path + dataset + '/GT/'
    test_loader = test_dataset(image_root, depth_root, gt_root, opt.testsize)
    start_time = time.time()
    for i in range(test_loader.size):
        image, depth, gt, name = test_loader.load_data()
        name = name.split('/')[-1]
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()
        depth = depth.cuda()
        # pre, _ = model(image, depth)
        pre, e = model(image, depth)
        # pre = model(depth)
        pre = F.interpolate(pre, size=gt.shape, mode='bilinear', align_corners=False)
        pre = pre.sigmoid().data.cpu().numpy().squeeze()
        pre = (pre - pre.min()) / (pre.max() - pre.min() + 1e-8)
        cv2.imwrite(save_path + name, pre*255)
        # save edge---------------------------
        e = F.interpolate(e, size=gt.shape, mode='bilinear', align_corners=False)
        e = e.sigmoid().data.cpu().numpy().squeeze()
        e = (e - e.min()) / (e.max() - e.min() + 1e-8)
        cv2.imwrite(save_path_edge + name, e * 255)
    print("Dataset:{} testing completed.".format(dataset))
    end_time = time.time()
print("Test Done!")
print("test time is: {}".format(end_time-start_time))




