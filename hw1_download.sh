#!/bin/sh

pip install pycocotools
pip install torch
pip install torchvision


export fileid=1VRqRsZ2UBay-UszBazAB2X_xn5qFCPEz
export filename=model.pt

## WGET ##
wget --save-cookies cookies.txt 'https://docs.google.com/uc?export=download&id='$fileid -O- \
     | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1/p' > confirm.txt

wget --load-cookies cookies.txt -O $filename \
     'https://docs.google.com/uc?export=download&id='$fileid'&confirm='$(<confirm.txt)