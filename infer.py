import os
import json
import torch
import torchvision.transforms as T

import argparse
from dataset_infer import MyDataset
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image, ImageDraw



def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_transform = T.Compose([T.ToTensor()])

    if not os.path.exists(args.data_root_dir):
        raise FileNotFoundError("dataset dir not exist!")

    batch_size = args.batch_size
    nw = os.cpu_count()

    data_list = os.listdir(args.data_root_dir)
    data_list = [x for x in data_list if x.endswith(".jpg")]

    # load validation data set
    test_dataset = MyDataset(args.data_root_dir, data_list, data_transform)
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                      batch_size=batch_size,
                                                      shuffle=False,
                                                      num_workers=nw,
                                                      collate_fn=test_dataset.collate_fn)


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

    checkpoint = torch.load(os.path.join(args.model_save_dir, 'model.pt'))
    model.load_state_dict(checkpoint['model'])


    outputList = []
    model.eval()
    for i, data in enumerate(test_dataloader):
        images = data
        images = list(image.to(device) for image in images)
        with torch.no_grad():
            preds = model(images)
        outputList = outputList + preds

    for imgPred in outputList:
        #for idx in range(len(imgPred['labels'])):
        #    imgPred['labels'][idx] = imgPred['labels'][idx] - 1
        #keep = torchvision.ops.nms(imgPred['boxes'], imgPred['scores'], 0.3)
        #imgPred['labels'] = imgPred['labels'][keep]
        #imgPred['boxes'] = imgPred['boxes'][keep]
        #imgPred['scores'] = imgPred['scores'][keep]

        imgPred['labels'] = imgPred['labels'].tolist()
        imgPred['boxes'] = imgPred['boxes'].tolist()
        imgPred['scores'] = imgPred['scores'].tolist()
            

    id2label = {0: "creatures",
                1: "fish",
                2: "jellyfish",
                3: "penguin",
                4: "puffin",
                5: "shark",
                6: "starfish",
                7: "stingray"}
    outputData = {}
    for i, img_name in enumerate(data_list):
        outputData[img_name] = outputList[i]
        if img_name == 'IMG_2574_jpeg_jpg.rf.ca0c3ad32384309a61e92d9a8bef87b9.jpg':
            image = Image.open(os.path.join(args.data_root_dir, img_name))
            draw = ImageDraw.Draw(image, "RGBA")
            annotation = outputList[i]
            for j in range(len(annotation['boxes'])):
                box = annotation['boxes'][j]
                class_idx = annotation['labels'][j]
                x1,y1,x2,y2 = tuple(box)
                draw.rectangle((x1,y1,x2,y2), outline='red', width=1)
                draw.text((x1, y1), id2label[class_idx], fill='white')
            #image.save("./test.jpg")

    with open(args.output_path, 'w+') as jsonfile:
        json.dump(outputData, jsonfile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_save_dir', type=str, default='./')
    parser.add_argument('--data_root_dir', type=str, default='./hw1_data/hw1_dataset')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--output_path', type=str, default='./pred.json')
    #parser.add_argument('--model_path', type=str, default='./bestModel.pt')


    args = parser.parse_args()
    # version = torch.version.__version__[:5]
    # print('torch version is {}'.format(version))
    main(args)