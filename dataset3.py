import torchvision
import os


class CocoDetection(torchvision.datasets.CocoDetection):
    def __init__(self, img_folder, processor, train=True):
        ann_file = os.path.join(img_folder, '_annotations.coco.json')
        super(CocoDetection, self).__init__(img_folder, ann_file)
        self.processor = processor

    def __getitem__(self, idx):
        # read in PIL image and target in COCO format
        # feel free to add data augmentation here before passing them to the next step
        img, target = super(CocoDetection, self).__getitem__(idx)
        
        # preprocess image and target (converting target to DETR format, resizing + normalization of both image and target)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}
        encoding = self.processor(images=img, annotations=target, return_tensors="pt", do_pad=False)
        pixel_values = encoding["pixel_values"].squeeze() # remove batch dimension
        target = encoding["labels"][0] # remove batch dimension

        return pixel_values, target
    
    def getIdx(self, idx):
        img, target = super(CocoDetection, self).__getitem__(idx)
        return target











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