from torch.utils.data import Dataset
from pycocotools.coco import COCO
import json
import os
from PIL import Image
import torch


class MyDataset(Dataset):
    def __init__(self, root_dir, data_list, transforms=None) -> None:
        super().__init__()

        self.root_dir = root_dir
        self.data_list = data_list
        self.transforms = transforms

    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.data_list[idx])
        image = Image.open(img_path)
        

        if self.transforms is not None:
            image = self.transforms(image)

        return image

    @staticmethod
    def collate_fn(batch):
        return batch