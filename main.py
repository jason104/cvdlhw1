import os
import json
import torch
import torchvision.transforms as T


# from config.train_config import cfg
# from dataloader.coco_dataset import coco
#from utils.evaluate_utils import evaluate
#from utils.im_utils import Compose, ToTensor, RandomHorizontalFlip
#from utils.plot_utils import plot_loss_and_lr, plot_map
#from utils.train_utils import train_one_epoch, write_tb, create_model

import argparse
from dataset import MyDataset
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
#from engine import train_one_epoch, evaluate
from pprint import pprint
import random
from torchvision.transforms import functional as F



def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using {} device training.".format(device.type))

    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)

    # tensorboard writer
    # writer = SummaryWriter(os.path.join(args.model_save_dir, 'epoch_log'))

    data_transform = {
        #"train": Compose([ToTensor(), RandomHorizontalFlip(args.train_horizon_flip_prob)]),
        "train": Compose([ToTensor(), RandomHorizontalFlip(0.5)]),
        "valid": Compose([ToTensor()])
    }

    if not os.path.exists(args.data_root_dir):
        raise FileNotFoundError("dataset dir not exist!")

    # load train data set
    train_dataset = MyDataset(os.path.join(args.data_root_dir, 'train'), data_transform["train"])
    batch_size = args.batch_size
    nw = os.cpu_count()
    # nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    # print('Using {} dataloader workers'.format(nw))
    train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=batch_size,
                                                   shuffle=True,
                                                   num_workers=nw,
                                                   collate_fn=train_dataset.collate_fn)

    # load validation data set
    val_dataset = MyDataset(os.path.join(args.data_root_dir, 'valid'), data_transform["valid"])
    val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                      batch_size=batch_size,
                                                      shuffle=False,
                                                      num_workers=nw,
                                                      collate_fn=train_dataset.collate_fn)


    # load a model pre-trained on COCO
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")

    # replace the classifier with a new one, that has
    # num_classes which is user-defined
    num_classes = 8  # 1 class (person) + background
    # get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    model = model.to(device)

    # define optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr,
                                momentum=args.momentum, weight_decay=args.weight_decay)

    # learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                   step_size=args.lr_dec_step_size,
                                                   gamma=args.lr_gamma)

    # train from pretrained weights
    if args.resume:
        checkpoint = torch.load(os.path.join(args.model_save_dir, 'model.pt'))
        model.load_state_dict(checkpoint['model'])
        #print('current epoch is {}'.format(checkpoint['epoch']))
        #optimizer.load_state_dict(checkpoint['optimizer'])
        #lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        #args.start_epoch = checkpoint['epoch'] + 1
        #print("the training process from epoch{}...".format(args.start_epoch))

        outputList = []
        targetList = []
        model.eval()
        for i, data in enumerate(val_dataloader):
            images, targets = data
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.no_grad():
                preds = model(images)
            outputList = outputList + preds
            targetList = targetList + targets

        #for imgPred in best_output_list:
        #    for idx in range(len(imgPred['labels'])):
        #        imgPred['labels'][idx] = imgPred['labels'][idx] - 1
        #    keep = torchvision.ops.nms(imgPred['boxes'], imgPred['scores'], 0.7)
        #    imgPred['labels'] = imgPred['labels'][keep].tolist()
        #    imgPred['boxes'] = imgPred['boxes'][keep].tolist()
        #    imgPred['scores'] = imgPred['scores'][keep].tolist()
            
        anno_file = os.path.join(args.data_root_dir, 'valid', '_annotations.coco.json')
        with open(anno_file) as tmp:
            anno = json.load(tmp)
        outputData = {}
        for i, img in enumerate(anno['images']):
            outputData[img['file_name']] = outputList[i]
        with open(args.output_path, 'w+') as jsonfile:
            json.dump(outputData, jsonfile)

        
    learning_rate = []
    train_loss_list = []

    best_mAP = 0.0
    best_output_list = []


    if not args.resume:
        for epoch in range(args.num_epochs):
            print("epoch {}".format(epoch))
            train_loss = 0.0
            model.train()
            for i, data in enumerate(train_dataloader):
                #print("batch {}".format(i))
                images, targets = data
                images = list(image.to(device) for image in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)

                losses = sum(loss for loss in loss_dict.values())
                loss_value = losses.item()
                train_loss += loss_value
                optimizer.zero_grad()
                losses.backward()
                optimizer.step()

                #metric.update(preds, target)
                #pprint(metric.compute())
            train_loss_list.append(train_loss)
            lr_scheduler.step()
            
            outputList = []
            targetList = []
            model.eval()
            for i, data in enumerate(val_dataloader):
                images, targets = data
                images = list(image.to(device) for image in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                
                with torch.no_grad():
                    preds = model(images)

                #losses = sum(loss for loss in loss_dict.values())
                #loss_value = losses.item()
                #val_loss_list.append(loss_value)
                #val_acc += loss_value
                #boxed, labels, scores = tuple(zip(*outputList))
                outputList = outputList + preds
                targetList = targetList + targets

            metric = MeanAveragePrecision()
            for i in range(len(outputList)):
                metric.update([outputList[i]], [targetList[i]])
            result = metric.compute()
            pprint(result)
            mAP = result['map'].item()
            if (not best_output_list) or mAP > best_mAP:
                best_mAP = mAP
                best_output_list = outputList
                torch.save({
                #'epoch': epoch,
                'model': model.state_dict()},
                #'optimizer_state_dict': optimizer.state_dict(),
                args.model_save_dir + 'model.pt')

        #for imgPred in best_output_list:
            #for idx in range(len(imgPred['labels'])):
            #    imgPred['labels'][idx] = imgPred['labels'][idx] - 1
            #keep = torchvision.ops.nms(imgPred['boxes'], imgPred['scores'], 0.7)
            #imgPred['labels'] = imgPred['labels'][keep]
            #imgPred['boxes'] = imgPred['boxes'][keep]
            #imgPred['scores'] = imgPred['scores'][keep]

        anno_file = os.path.join(args.data_root_dir, 'valid', '_annotations.coco.json')
        with open(anno_file) as tmp:
            anno = json.load(tmp)

        metric = MeanAveragePrecision()
        for i in range(len(best_output_list)):
            gt_data = {'boxes':[],
               'labels':[],
               'image_id':[],
               'area':[],
               'iscrowd':[]}
    
            for annotation in anno['annotations']:
                if annotation["image_id"] == anno['images'][i]['id']:
                    bbox = annotation['bbox']
                    bbox[2] += bbox[0]
                    bbox[3] += bbox[1]
                    gt_data['boxes'].append(bbox)
                    gt_data['labels'].append(annotation['category_id'])
                    gt_data['image_id'].append(anno['images'][i]['id'])
                    gt_data['area'].append(annotation['area'])
                    gt_data['iscrowd'].append(annotation['iscrowd'])
            gt_data = [{k: torch.tensor(v).to(device) for k, v in gt_data.items()}]
            metric.update([best_output_list[i]], gt_data)
        result = metric.compute()
        pprint(result)

        for imgPred in best_output_list:
            imgPred['labels'] = imgPred['labels'].tolist()
            imgPred['boxes'] = imgPred['boxes'].tolist()
            imgPred['scores'] = imgPred['scores'].tolist()
            
        
        outputData = {}
        for i, img in enumerate(anno['images']):
            outputData[img['file_name']] = best_output_list[i]
        with open(args.output_path, 'w+') as jsonfile:
            json.dump(outputData, jsonfile)


class Compose(object):

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

class RandomHorizontalFlip(object):

    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            height, width = image.shape[-2:]
            image = image.flip(-1)
            bbox = target["boxes"]
            # bbox: xmin, ymin, xmax, ymax
            bbox[:, [0, 2]] = width - bbox[:, [2, 0]]
            target["boxes"] = bbox
        return image, target

class ToTensor(object):

    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_save_dir', type=str, default='./')
    parser.add_argument('--data_root_dir', type=str,
                        default='./hw1_data/hw1_dataset')
    parser.add_argument('--batch_size', type=int, default=4)
    #parser.add_argument('--train_horizon_flip_prob', type=float, default=0)
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--output_path', type=str, default='./pred.json')
    parser.add_argument('--resume', action='store_true')
    #parser.add_argument('--model_path', type=str, default='./bestModel.pt')
    parser.add_argument('--lr_gamma', type=float, default=0.66)
    parser.add_argument('--lr_dec_step_size', type=int, default=5)
    parser.add_argument('--num_epochs', type=int, default=12)

    args = parser.parse_args()
    # version = torch.version.__version__[:5]
    # print('torch version is {}'.format(version))
    main(args)



