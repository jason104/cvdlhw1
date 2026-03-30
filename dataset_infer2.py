from torch.utils.data import Dataset
import os
from PIL import Image


class MyDataset(Dataset):
    def __init__(self, img_folder, data_list, processor):
        #ann_file = os.path.join(img_folder, '_annotations.coco.json')
        #super(CocoDetection, self).__init__(img_folder, ann_file)
        self.processor = processor
        self.data_list = data_list
        self.img_folder = img_folder

    def __getitem__(self, idx):
        # read in PIL image and target in COCO format
        # feel free to add data augmentation here before passing them to the next step
        #img, target = super(CocoDetection, self).__getitem__(idx)

        img_path = os.path.join(self.img_folder, self.data_list[idx])
        image = Image.open(img_path)
        width, height = image.size
        
        # preprocess image and target (converting target to DETR format, resizing + normalization of both image and target)
        #image_id = self.ids[idx]
        #target = {'image_id': image_id, 'annotations': target}
        encoding = self.processor(images=image, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze() # remove batch dimension
        #target = encoding["labels"][0] # remove batch dimension

        return pixel_values, (width, height, self.data_list[idx])
    
    #def getIdx(self, idx):
    #    img, target = super(CocoDetection, self).__getitem__(idx)
    #    return target

    def __len__(self):
        return len(self.data_list)







#class CocoDetection(torchvision.datasets.CocoDetection):
#    def __init__(self, img_folder, feature_extractor):
#        ann_file = os.path.join(img_folder, "_annotations.coco.json")
#        super(CocoDetection, self).__init__(img_folder, ann_file)
#        self.feature_extractor = feature_extractor

#    def __getitem__(self, idx):
        # read in PIL image and target in COCO format
#        img, target = super(CocoDetection, self).__getitem__(idx)
        
        # preprocess image and target (converting target to DETR format, resizing + normalization of both image and target)
#        image_id = self.ids[idx]
#        target = {'image_id': image_id, 'annotations': target}
#        encoding = self.feature_extractor(images=img, annotations=target, return_tensors="pt")
#        pixel_values = encoding["pixel_values"].squeeze() # remove batch dimension
#        target = encoding["labels"][0] # remove batch dimension

#        return pixel_values, target