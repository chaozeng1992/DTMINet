from torch.utils import data
import os
from PIL import Image


class EvalDataset(data.Dataset):
    def __init__(self, pred_root, label_root):
        # pred_names = os.listdir(pred_root)
        # label_names = os.listdir(label_root)
        pred_names = [entry for entry in os.listdir(pred_root) if not os.path.isdir(os.path.join(pred_root, entry))]
        label_names = [entry for entry in os.listdir(label_root) if not os.path.isdir(os.path.join(label_root, entry))]

        self.image_path = list(
            map(lambda x: os.path.join(pred_root, x), pred_names))
        self.label_path = list(
            map(lambda x: os.path.join(label_root, x), label_names)) # pred_names

    def __getitem__(self, item):
        pred = Image.open(self.image_path[item]).convert('L')
        gt = Image.open(self.label_path[item]).convert('L')
        if pred.size != gt.size:
            pred = pred.resize(gt.size, Image.BILINEAR)
        return pred, gt

    def __len__(self):
        return len(self.image_path)
