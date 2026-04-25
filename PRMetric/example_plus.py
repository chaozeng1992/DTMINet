#!/usr/bin/python3
# -*- coding:utf-8 -*-
# project:transod
# file:example_plus.py
# author: chao.zeng@CityU
# time: 2/24/22 3:36 AM

from autoMetric import *
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='NLPR', help='epoch number')
opt = parser.parse_args()
if __name__=="__main__":
	print('testing on dataset {}'.format(opt.dataset))

	# cnnproblist = fileList('./probgraph/kaggle/matlab/', '*.png')
	# unetproblist = fileList('./probgraph/kaggle/unet/','*.png')
	# resproblist = fileList('./probgraph/kaggle/Resiudal/','*.png')

	# UCNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/UCNet/NJU2K/','*.png')
	gtlist = fileList('/home/z/data/_rgbd/CDINet_test_data/{}/GT/'.format(opt.dataset), '*.png')
	DMRA_s = fileList('/home/z/_rgbd/transod/visual_comparison/DMRA/{}/'.format(opt.dataset),'*.png')
	Adele_s = fileList('/home/z/_rgbd/transod/visual_comparison/Adele/{}/'.format(opt.dataset), '*.png')
	CMWNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/CMWNet/{}/'.format(opt.dataset), '*.png')
	cmSalGAN_s = fileList('/home/z/_rgbd/transod/visual_comparison/cmSalGAN/{}/'.format(opt.dataset), '*.png')
	CoNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/CoNet/{}/'.format(opt.dataset), '*.png')
	CDINet_s = fileList('/home/z/_rgbd/transod/visual_comparison/CDINet/{}/'.format(opt.dataset), '*.png')
	HDFNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/HDFNet/{}/'.format(opt.dataset), '*.png')
	HAINet_s = fileList('/home/z/_rgbd/transod/visual_comparison/HAINet/{}/'.format(opt.dataset), '*.png')
	RD3D_s = fileList('/home/z/_rgbd/transod/visual_comparison/RD3D/{}/'.format(opt.dataset), '*.png')
	S2MA_s = fileList('/home/z/_rgbd/transod/visual_comparison/S2MA/{}/'.format(opt.dataset), '*.png')
	TriTransNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/TriTransNet/{}/'.format(opt.dataset), '*.png')
	UCNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/UCNet/{}/'.format(opt.dataset), '*.png')
	DTMINet_s = fileList('../saliency_maps/{}/'.format(opt.dataset), '*.png')
	# modelName=['matlab','unet','resunet']
	# modelName=['DMRA', 'Adele', 'CMWNet', 'CoNet', 'HDFNet', 'HAINet', 'TriTransNet', 'DTMINet']
	if opt.dataset == 'NJU2K':
		modelName = ['DTMINet', 'DMRA', 'Adele', 'CMWNet', 'cmSalGAN', 'CoNet', 'CDINet', 'HDFNet', 'HAINet', 'RD3D', 'TriTransNet']
		model_list = [DTMINet_s, DMRA_s, Adele_s, CMWNet_s, cmSalGAN_s, CoNet_s, CDINet_s, HDFNet_s, HAINet_s, RD3D_s, TriTransNet_s]
	elif opt.dataset == 'NLPR':
		modelName = ['DTMINet', 'DMRA', 'Adele', 'CMWNet', 'cmSalGAN', 'CoNet', 'CDINet', 'HDFNet', 'HAINet', 'RD3D', 'S2MA',
					 'TriTransNet', 'UCNet']
		model_list = [DTMINet_s, DMRA_s, Adele_s, CMWNet_s, cmSalGAN_s, CoNet_s, CDINet_s, HDFNet_s, HAINet_s, RD3D_s, S2MA_s,
					  TriTransNet_s, UCNet_s]
	elif opt.dataset == 'DUT':
		modelName = ['DTMINet', 'DMRA', 'Adele', 'CMWNet', 'cmSalGAN', 'CoNet', 'CDINet', 'HDFNet', 'HAINet', 'RD3D', 'S2MA',
					 'TriTransNet']
		model_list = [DTMINet_s, DMRA_s, Adele_s, CMWNet_s, cmSalGAN_s, CoNet_s, CDINet_s, HDFNet_s, HAINet_s, RD3D_s, S2MA_s,
					  TriTransNet_s]
	elif opt.dataset == 'SIP':
		modelName = ['DTMINet', 'DMRA', 'CMWNet', 'cmSalGAN', 'CoNet', 'CDINet', 'HAINet', 'RD3D', 'S2MA',
					 'TriTransNet', 'UCNet']
		model_list = [DTMINet_s, DMRA_s, CMWNet_s, cmSalGAN_s, CoNet_s, CDINet_s, HAINet_s, RD3D_s, S2MA_s,
					  TriTransNet_s, UCNet_s]
	elif opt.dataset == 'STEREO':
		modelName = ['DTMINet', 'DMRA', 'Adele', 'cmSalGAN', 'CoNet', 'CDINet', 'HDFNet',
					 'TriTransNet']
		model_list = [DTMINet_s, DMRA_s, Adele_s, cmSalGAN_s, CoNet_s, CDINet_s, HDFNet_s,
					  TriTransNet_s]
	else:
		modelName = []
		model_list = []

	# drawCurve(gtlist,[unetproblist,cnnproblist,resproblist],modelName,'kaggle')
	drawCurve(gtlist, model_list, modelName, opt.dataset)

