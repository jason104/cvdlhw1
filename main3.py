from transformers import DetrForObjectDetection, DetrImageProcessor
from transformers import AutoImageProcessor, DetaForObjectDetection
from torch.utils.data import DataLoader
import os
import torch
import argparse
import pytorch_lightning as pl
from pytorch_lightning import Trainer
#from coco_eval import CocoEvaluator
from tqdm.notebook import tqdm
from dataset3 import CocoDetection
import json
from pprint import pprint
from torchmetrics.detection.mean_ap import MeanAveragePrecision


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using {} device training.".format(device.type))

    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)


    #processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    processor = AutoImageProcessor.from_pretrained("jozhang97/deta-resnet-50")

    train_dataset = CocoDetection(img_folder=os.path.join(args.data_root_dir, 'train'), processor=processor)
    val_dataset = CocoDetection(img_folder=os.path.join(args.data_root_dir, 'valid'), processor=processor, train=False)

    #processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    #model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

    def collate_fn(batch):
        pixel_values = [item[0] for item in batch]
        encoding = processor.pad(pixel_values, return_tensors="pt")
        labels = [item[1] for item in batch]
        batch = {}
        batch['pixel_values'] = encoding['pixel_values']
        batch['pixel_mask'] = encoding['pixel_mask']
        batch['labels'] = labels
        return batch


    print("Number of training examples:", len(train_dataset))
    print("Number of validation examples:", len(val_dataset))
        
    train_dataloader = DataLoader(train_dataset, collate_fn=collate_fn, batch_size=1, shuffle=True)
    val_dataloader = DataLoader(val_dataset, collate_fn=collate_fn, batch_size=1, shuffle=False)

    cats = train_dataset.coco.cats
    id2label = {k: v['name'] for k,v in cats.items()}

    
    

    #inputs = image_processor(images=image, return_tensors="pt")
    #train_dataset = CocoDetection(img_folder=f'{img_folder}/train', feature_extractor=feature_extractor)
    #val_dataset = CocoDetection(img_folder=f'{img_folder}/val', feature_extractor=feature_extractor, train=False)




    class Deta(pl.LightningModule):
        def __init__(self, lr, lr_backbone, weight_decay):
            super().__init__()
            # replace COCO classification head with custom head
            # we specify the "no_timm" variant here to not rely on the timm library
            # for the convolutional backbone
            self.model = DetaForObjectDetection.from_pretrained("jozhang97/deta-resnet-50",
                                                                #revision="no_timm", 
                                                                num_labels=len(id2label),
                                                                ignore_mismatched_sizes=True)
            # see https://github.com/PyTorchLightning/pytorch-lightning/pull/1896
            self.lr = lr
            self.lr_backbone = lr_backbone
            self.weight_decay = weight_decay

        def forward(self, pixel_values, pixel_mask):
            outputs = self.model(pixel_values=pixel_values, pixel_mask=pixel_mask)

            return outputs
        
        def common_step(self, batch, batch_idx):
            pixel_values = batch["pixel_values"]
            pixel_mask = batch["pixel_mask"]
            labels = [{k: v.to(self.device) for k, v in t.items()} for t in batch["labels"]]

            outputs = self.model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)

            loss = outputs.loss
            loss_dict = outputs.loss_dict

            return loss, loss_dict

        def training_step(self, batch, batch_idx):
            loss, loss_dict = self.common_step(batch, batch_idx)     
            # logs metrics for each training_step,
            # and the average across the epoch
            self.log("training_loss", loss)
            for k,v in loss_dict.items():
                self.log("train_" + k, v.item())

            return loss

        def validation_step(self, batch, batch_idx):
            loss, loss_dict = self.common_step(batch, batch_idx)     
            self.log("validation_loss", loss)
            for k,v in loss_dict.items():
                self.log("validation_" + k, v.item())

            return loss

        def configure_optimizers(self):
            param_dicts = [
                {"params": [p for n, p in self.named_parameters() if "backbone" not in n and p.requires_grad]},
                {
                    "params": [p for n, p in self.named_parameters() if "backbone" in n and p.requires_grad],
                    "lr": self.lr_backbone,
                },
            ]
            optimizer = torch.optim.AdamW(param_dicts, lr=self.lr, weight_decay=self.weight_decay)
            
            return optimizer

        def train_dataloader(self):
            return train_dataloader

        def val_dataloader(self):
            return val_dataloader

    model = Deta(lr=1e-4, lr_backbone=1e-5, weight_decay=1e-4)

    if args.resume:
        checkpoint = torch.load(os.path.join(args.model_save_dir, 'model.pt'))
        model.load_state_dict(checkpoint['model'])
    else:
        trainer = Trainer(gpus=1, max_steps=args.num_steps, gradient_clip_val=0.1)
        trainer.fit(model)
    
    torch.save({
                #'epoch': epoch,
                'model': model.state_dict()},
                #'optimizer_state_dict': optimizer.state_dict(),
                args.model_save_dir + 'model.pt')
    
    model = model.to(device)

    checkpoint = torch.load(os.path.join(args.model_save_dir, 'model.pt'))
    model.load_state_dict(checkpoint['model'])


    #def prepare_for_coco_detection(predictions, anno_file):
    #    coco_results = []
    #    for original_id, prediction in predictions.items():
    #        if len(prediction) == 0:
    #            continue

    #        boxes = prediction["boxes"].tolist()
    #        scores = prediction["scores"].tolist()
    #        labels = prediction["labels"].tolist()

    #        coco_results.extend(
    #            [
    #                {
    #                    "image_id": original_id,
    #                    "category_id": labels[k],
    #                    "bbox": box,
    #                    "score": scores[k],
    #                }
    #                for k, box in enumerate(boxes)
    #            ]
    #        )

    #        with open(anno_file) as tmp:
    #            anno = json.load(tmp)
    #        outputData = {}
    #        for i, img in enumerate(anno['images']):
    #            outputData[img['file_name']] = best_output_list[i]
    #    return coco_results
    #evaluator = CocoEvaluator(coco_gt=val_dataset.coco, iou_types=["bbox"])

    print("Running evaluation...")
    #model = model.to(device)
    outputList = []
    targetList = []
    metric = MeanAveragePrecision()
    model.eval()
    for idx, batch in enumerate(tqdm(val_dataloader)):
        # get the inputs
        pixel_values = batch["pixel_values"].to(device)
        pixel_mask = batch["pixel_mask"].to(device)
        labels = [{k: v for k, v in t.items()} for t in batch["labels"]] # these are in DETR format, resized + normalized

        # forward pass
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)

        # turn into a list of dictionaries (one item for each example in the batch)
        orig_target_sizes = torch.stack([target["orig_size"] for target in labels], dim=0)
        results = processor.post_process_object_detection(outputs, target_sizes=orig_target_sizes)
        results = [{k: v.to("cpu") for k, v in t.items()} for t in results]
        outputList = outputList + results
        #targetList = targetList + labels

        cnt = 0
        for label in labels:
            boxes = []
            labels2 = []
            if 'boxes' not in label.keys() or len(label['boxes']) == 0:
                boxes = torch.zeros((0, 4), dtype=torch.float32)
            else:
                for obj in label['boxes']:
                    #obj['clean_bbox'] = [x1, y1, x2, y2]
                    boxes.append([obj[0], obj[1], obj[0] + obj[2], obj[1] + obj[3]])
                for cat in label['class_labels']:
                    labels2.append(int(cat))         
                boxes = torch.as_tensor(boxes, dtype=torch.float32)

            labels2 = torch.as_tensor(labels2, dtype=torch.int64)
            target = {"boxes": boxes, "labels": labels2}
            targetList.append(target)
            metric.update([results[cnt]], [target])
            cnt += 1

        # provide to metric
        # metric expects a list of dictionaries, each item 
        # containing image_id, category_id, bbox and score keys 
        #predictions = {target['image_id'].item(): output for target, output in zip(labels, results)}
        #predictions = prepare_for_coco_detection(predictions)
        #evaluator.update(predictions)


    #for i in range(len(val_dataset)):
    #    objs = val_dataset.getIdx(i)
    #    boxes = []
    #    labels = []
    #    for obj in objs:
            #obj['clean_bbox'] = [x1, y1, x2, y2]
    #        boxes.append([obj['bbox'][0], obj['bbox'][1], obj['bbox'][0] + obj['bbox'][2], obj['bbox'][1] + obj['bbox'][3]])
    #        labels.append(int(obj["category_id"]))
    #    if len(objs) == 0:
    #        boxes = torch.zeros((0, 4), dtype=torch.float32)
    #    else:
    #        boxes = torch.as_tensor(boxes, dtype=torch.float32)
    #    labels = torch.as_tensor(labels, dtype=torch.int64)
    #    target = {"boxes": boxes, "labels": labels}
        #targetList.append(target)
    #    metric.update(outputList[i], target)

    
    
    result = metric.compute()
    pprint(result)
    mAP = result['map'].item()

    for imgPred in outputList:
        #keep = torchvision.ops.nms(imgPred['boxes'], imgPred['scores'], 0.7)
        imgPred['labels'] = imgPred['labels'].tolist()
        imgPred['boxes'] = imgPred['boxes'].tolist()
        imgPred['scores'] = imgPred['scores'].tolist()

    anno_file = os.path.join(args.data_root_dir, 'valid', '_annotations.coco.json')
    with open(anno_file) as tmp:
            anno = json.load(tmp)
    outputData = {}
    for i, img in enumerate(anno['images']):
        outputData[img['file_name']] = outputList[i]
    with open(args.output_path, 'w+') as jsonfile:
        json.dump(outputData, jsonfile)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_save_dir', type=str, default='./')
    parser.add_argument('--data_root_dir', type=str,
                        default='./hw1_data/hw1_dataset')
    #parser.add_argument('--batch_size', type=int, default=4)
    #parser.add_argument('--train_horizon_flip_prob', type=float, default=0)
    #parser.add_argument('--lr', type=float, default=5e-3)
    #parser.add_argument('--momentum', type=float, default=0.9)
    #parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--output_path', type=str, default='./pred.json')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--model_path', type=str, default='./bestModel.pt')
    #parser.add_argument('--lr_gamma', type=float, default=0.33)
    #parser.add_argument('--lr_dec_step_size', type=int, default=10)
    parser.add_argument('--num_steps', type=int, default=1000)

    args = parser.parse_args()
    # version = torch.version.__version__[:5]
    # print('torch version is {}'.format(version))
    main(args)