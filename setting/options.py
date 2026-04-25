import argparse

parser = argparse.ArgumentParser()
# train set
parser.add_argument('--epoch', type=int, default=300, # 120
                    help='epoch number')
parser.add_argument('--lr', type=float, default=5e-5, # 1e-4
                    help='learning rate')
parser.add_argument('--batchsize', type=int, default=3,
                    help='training batch size')
parser.add_argument('--trainsize', type=int, default=384, # 256
                    help='training image size')
parser.add_argument('--clip', type=float, default=0.5,
                    help='gradient clipping margin')
parser.add_argument('--model', type=str, default='vgg16',
                    help='backbone')
parser.add_argument('--decay_rate', type=float, default=0.1,
                    help='decay rate of learning rate')
parser.add_argument('--decay_epoch', type=int, default=100,
                    help='every n epochs decay learning rate')
parser.add_argument('--load', type=str, default=None,
                    help='train from checkpoints')
parser.add_argument('--gpu_id', type=str, default='0',
                    help='gpu')
# train set
parser.add_argument('--rgb_root', type=str, default='/home/z/data/_rgbd/CDINet_train_data/RGB/',
                    help='the training rgb images root')
parser.add_argument('--depth_root', type=str, default='/home/z/data/_rgbd/CDINet_train_data/depth/',
                    help='the training depth images root')
parser.add_argument('--gt_root', type=str, default='/home/z/data/_rgbd/CDINet_train_data/GT/',
                    help='the training gt images root')
parser.add_argument('--edge_root', type=str, default='/home/z/data/_rgbd/CDINet_train_data/edge/',
                    help='the training edge images root')
# validation set
parser.add_argument('--val_rgb_root', type=str, default='/home/z/data/_rgbd/cdinet_val_data/RGB/',
                    help='the training rgb images root')
parser.add_argument('--val_depth_root', type=str, default='/home/z/data/_rgbd/cdinet_val_data/depth/',
                    help='the training depth images root')
parser.add_argument('--val_gt_root', type=str, default='/home/z/data/_rgbd/cdinet_val_data/GT/',
                    help='the training gt images root')

parser.add_argument('--save_path', type=str, default='./pth/', help='the path to save models and logs')
# test set
parser.add_argument('--testsize', type=int, default=384,
                    help='testing image size')
parser.add_argument('--test_path', type=str, default='D:\\data\\sod-data\\CDINet_test_data\\',
                    help='test dataset path')
parser.add_argument('--test_model', type=str, default='./pth/DTMINet_epoch_best.pth',  # CDINet_epoch_120.pth
                    help='load the model for testing')

# add config for swim_transformer

# config for swim_transformer
parser.add_argument('--root_path', type=str,
                    default='../data/Synapse/train_npz', help='root dir for data')
parser.add_argument('--dataset', type=str,
                    default='Sodr', help='experiment_name') # Synapse
parser.add_argument('--list_dir', type=str,
                    default='./lists/lists_Synapse', help='list dir')
parser.add_argument('--num_classes', type=int,
                    default=1, help='output channel of network') # 9
parser.add_argument('--output_dir', type=str, help='output dir')
# zc
# parser.add_argument('--rgb_root', type=str, default="/home/z/_rgbd/CDINet/data/CDINet_train_data/RGB/", help='rgb_root')
# parser.add_argument('--depth_root', type=str, default="/home/z/_rgbd/CDINet/data/CDINet_train_data/depth/", help='depth_root')
# parser.add_argument('--gt_root', type=str, default="/home/z/_rgbd/CDINet/data/CDINet_train_data/GT/", help='gt_root')
# parser.add_argument('--trainsize', type=int, default=224,  # 256
#                     help='training image size')

parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=150, help='maximum epoch number to train')
# parser.add_argument('--batch_size', type=int,
#                     default=24, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--cfg', type=str, metavar="FILE", default='configs/swin_tiny_patch4_window7_224_lite.yaml', help='path to config file', ) # required=False,
parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                            'full: cache all data, '
                            'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')



opt = parser.parse_args()
# if opt.dataset == "Synapse":
#     opt.root_path = os.path.join(opt.root_path, "train_npz")

