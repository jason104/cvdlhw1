from transformers import DetrForObjectDetection, DetrImageProcessor
from torch.utils.data import DataLoader
import os
import torch
import argparse
#from coco_eval import CocoEvaluator
#from tqdm.notebook import tqdm
from dataset_infer2 import MyDataset
import json
from pprint import pprint
from PIL import Image, ImageDraw



def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using {} device training.".format(device.type))

    if not os.path.exists(args.model_save_dir):
        os.makedirs(args.model_save_dir)

    data_list = os.listdir(args.data_root_dir)
    data_list = [x for x in data_list if x.endswith(".jpg")]

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    test_dataset = MyDataset(img_folder=args.data_root_dir,data_list=data_list, processor=processor)

    #processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    #model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

    def collate_fn(batch):
        pixel_values = [item[0] for item in batch]
        encoding = processor.pad(pixel_values, return_tensors="pt")
        info = [item[1] for item in batch]
        batch = {}
        batch['pixel_values'] = encoding['pixel_values']
        batch['pixel_mask'] = encoding['pixel_mask']
        batch['info'] = info
        return batch


    #print("Number of test examples:", len(test_dataset))
        
    test_dataloader = DataLoader(test_dataset, collate_fn=collate_fn, batch_size=4, shuffle=False)

    #id2label = {k: v['name'] for k,v in cats.items()}

    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50",
                                                                revision="no_timm", 
                                                                num_labels=8,
                                                                ignore_mismatched_sizes=True)
    model = model.to(device)

    checkpoint = torch.load(os.path.join(args.model_save_dir, 'model.pt'))
    model.load_state_dict(checkpoint['model'])

    outputList = []
    imgNames = []
    model.eval()
    for idx, batch in enumerate(test_dataloader):
        # get the inputs
        pixel_values = batch["pixel_values"].to(device)
        pixel_mask = batch["pixel_mask"].to(device)
        #labels = [{k: v for k, v in t.items()} for t in batch["labels"]] # these are in DETR format, resized + normalized
        #print(pixel_values[0].shape, batch['info'][0])

        # forward pass
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)

        # turn into a list of dictionaries (one item for each example in the batch)
        #orig_target_sizes = torch.stack([target["orig_size"] for target in labels], dim=0)
        orig_target_sizes = [(c[1], c[0]) for c in batch['info']]
        names = [c[2] for c in batch['info']]
        results = processor.post_process_object_detection(outputs, target_sizes=orig_target_sizes)
        results = [{k: v.to("cpu") for k, v in t.items()} for t in results]
        outputList = outputList + results
        imgNames = imgNames + names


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
    for i in range(len(outputList)):
        outputData[imgNames[i]] = outputList[i]
        if imgNames[i] == 'IMG_2574_jpeg_jpg.rf.ca0c3ad32384309a61e92d9a8bef87b9.jpg':
            image = Image.open(os.path.join(args.data_root_dir, imgNames[i]))
            draw = ImageDraw.Draw(image, "RGBA")
            annotation = outputList[i]
            for j in range(len(annotation['boxes'])):
                box = annotation['boxes'][j]
                class_idx = annotation['labels'][j]
                x1,y1,x2,y2 = tuple(box)
                draw.rectangle((x1,y1,x2,y2), outline='red', width=1)
                draw.text((x1, y1), id2label[class_idx], fill='white')
            #image.save("./test2.jpg")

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