from torch.utils.data import Dataset
from pycocotools.coco import COCO
import json
import os
from PIL import Image
import torch


class MyDataset(Dataset):
    def __init__(self, root_dir, transforms=None) -> None:
        super().__init__()

        self.root_dir = root_dir
        self.anno_file = os.path.join(root_dir, '_annotations.coco.json')
        self.transforms = transforms

        # load COCO API
        self.coco = COCO(self.anno_file)
        with open(self.anno_file) as tmp:
            self.anno = json.load(tmp)
        
        #self.classes = self._classes
        #self.num_classes = len(self.classes)
        #self.class_to_id = dict(list(zip(self.classes, list(range(self.num_classes)))))
        #self._class_to_coco_cat_id = dict(list(zip([c['name'] for c in cats],
        #                                           self._COCO.getCatIds())))

        #self.cat_id_to_class_id = dict([(self._class_to_coco_cat_id[cls],
        #                                       self._class_to_ind[cls])
        #                                      for cls in self._classes[1:]])

    def __len__(self):
        return len(self.anno['images'])
    
    def __getitem__(self, idx):
        a = self.anno['images'][idx]
        image_idx = a['id']
        cur_path = a['file_name']
        img_path = os.path.join(self.root_dir, cur_path)
        image = Image.open(img_path)

        #width = a['width']
        #height = a['height']

        #annoIds = self.coco.getAnnIds(imgIds=image_idx, iscrowd=None)
        #objs = self.coco.loadAnns(annoIds)

        # Sanitize bboxes -- some are invalid
        #boxes = []
        #labels = []
        #iscrowd = []
        #area = []
        #for obj in objs:
        #    x1 = obj['bbox'][0]
        #    y1 = obj['bbox'][1]
        #    x2 = obj['bbox'][0] + obj['bbox'][2]
        #    y2 = obj['bbox'][1] + obj['bbox'][3]
            
            #obj['clean_bbox'] = [x1, y1, x2, y2]
        #    boxes.append([x1, y1, x2, y2])
        #    labels.append(int(obj["category_id"]) + 1)
        #    iscrowd.append(int(obj["iscrowd"]))
        #    area.append(int(obj["area"]))
        #if len(objs) == 0:
        #    boxes = torch.zeros((0, 4), dtype=torch.float32)
        #else:
        #    boxes = torch.as_tensor(boxes, dtype=torch.float32)
        #labels = torch.as_tensor(labels, dtype=torch.int64)
        #iscrowd = torch.as_tensor(iscrowd, dtype=torch.uint8)
        #image_id = torch.tensor([image_idx], dtype=torch.int64)
        #area = torch.tensor(area, dtype=torch.int64)
        #boxes = np.zeros((num_objs, 4), dtype=np.float32)
        #gt_classes = np.zeros((num_objs), dtype=np.int32)

        #iscrowd = []
        #for ix, obj in enumerate(objs):
        #    cls = self.coco_cat_id_to_class_ind[obj['category_id']]
        #    boxes[ix, :] = obj['clean_bbox']
        #    gt_classes[ix] = cls
        #    iscrowd.append(int(obj["iscrowd"]))

        # convert everything into a torch.Tensor

        #boxes = torch.as_tensor(boxes, dtype=torch.float32)
        #gt_classes = torch.as_tensor(gt_classes, dtype=torch.int32)
        #iscrowd = torch.as_tensor(iscrowd, dtype=torch.int32)

        #area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])

        #target = {"boxes": boxes, "labels": labels, "image_id": image_id, "area": area, "iscrowd": iscrowd}
        #target = {"boxes": boxes, "labels": labels}

        gt_data = {'boxes':[],
               'labels':[],
               'image_id':[],
               'area':[],
               'iscrowd':[]}
        for annotation in self.anno['annotations']:
                if annotation["image_id"] == image_idx:
                    bbox = annotation['bbox']
                    bbox[2] += bbox[0]
                    bbox[3] += bbox[1]
                    gt_data['boxes'].append(bbox)
                    gt_data['labels'].append(annotation['category_id'])
                    gt_data['image_id'].append(image_idx)
                    gt_data['area'].append(annotation['area'])
                    gt_data['iscrowd'].append(annotation['iscrowd'])
        
        gt_data['labels'] = torch.as_tensor(gt_data['labels'], dtype=torch.int64)
        gt_data['iscrowd'] = torch.as_tensor(gt_data['iscrowd'], dtype=torch.uint8)
        gt_data['image_id'] = torch.tensor(gt_data['image_id'], dtype=torch.int64)
        gt_data['area'] = torch.tensor(gt_data['area'], dtype=torch.int64)
        gt_data['boxes'] = torch.tensor(gt_data['boxes'], dtype=torch.float32)
        #gt_data = {k: torch.tensor(v) for k, v in gt_data.items()}
        if len(gt_data['boxes']) == 0:
            gt_data['boxes'] = torch.zeros((0, 4), dtype=torch.float32)

        if self.transforms is not None:
            image, gt_data = self.transforms(image, gt_data)

        return image, gt_data

    @staticmethod
    def collate_fn(batch):
        return tuple(zip(*batch))