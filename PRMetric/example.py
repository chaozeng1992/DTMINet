from autoMetric import *



if __name__=="__main__":
	gtlist = fileList('/home/z/data/_rgbd/CDINet_test_data/NJU2K/GT/', '*.png')
	# cnnproblist = fileList('./probgraph/kaggle/matlab/', '*.png')
	# unetproblist = fileList('./probgraph/kaggle/unet/','*.png')
	# resproblist = fileList('./probgraph/kaggle/Resiudal/','*.png')

	# UCNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/UCNet/NJU2K/','*.png')

	DMRA_s = fileList('/home/z/_rgbd/transod/visual_comparison/DMRA/NJU2K/','*.png')
	Adele_s = fileList('/home/z/_rgbd/transod/visual_comparison/Adele/NJU2K/', '*.png')
	CMWNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/CMWNet/NJU2K/', '*.png')
	CoNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/CoNet/NJU2K/', '*.png')
	HDFNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/HDFNet/NJU2K/', '*.png')
	HAINet_s = fileList('/home/z/_rgbd/transod/visual_comparison/HAINet/NJU2K/', '*.png')
	TriTransNet_s = fileList('/home/z/_rgbd/transod/visual_comparison/TriTransNet/NJU2K/', '*.png')
	DTMINet_s = fileList('../saliency_maps/NJU2K/', '*.png')
	# modelName=['matlab','unet','resunet']
	modelName=['DMRA', 'Adele', 'CMWNet', 'CoNet', 'HDFNet', 'HAINet', 'TriTransNet', 'DTMINet']
	# modelName=['DMRA', 'Adele']

	# drawCurve(gtlist,[unetproblist,cnnproblist,resproblist],modelName,'kaggle')
	drawCurve(gtlist,[DMRA_s, Adele_s, CMWNet_s, CoNet_s, HDFNet_s, HAINet_s, TriTransNet_s, DTMINet_s], modelName, 'NJU2K')
	# drawCurve(gtlist,[DMRA_s, Adele_s], modelName, 'NJU2K')
