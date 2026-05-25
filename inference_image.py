import torch
import torchvision
import cv2
import argparse
import numpy as np
import torch.nn as nn
import glob
import os

from PIL import Image
from infer_utils import draw_segmentation_map, get_outputs
from torchvision.transforms import transforms as transforms
from class_names import INSTANCE_CATEGORY_NAMES as class_names

# Set OpenCV to use a different backend to avoid Qt issues
os.environ['OPENCV_IO_BACKEND'] = 'opencv-python'

parser = argparse.ArgumentParser()
parser.add_argument(
    '-i', 
    '--input', 
    required=True, 
    help='path to the input data'
)
parser.add_argument(
    '-o', 
    '--output', 
    required=True, 
    help='path to the input data'
)
parser.add_argument(
    '-t', 
    '--threshold', 
    default=0.5, 
    type=float,
    help='score threshold for discarding detection'
)
parser.add_argument(
    '-w',
    '--weights',
    default='out/checkpoint.pth',
    help='path to the trained wieght file'
)
parser.add_argument(
    '--show',
    action='store_true',
    help='whether to visualize the results in real-time on screen'
)
parser.add_argument(
    '--no-boxes',
    action='store_true',
    help='do not show bounding boxes, only show segmentation map'
)
args = parser.parse_args()
if args.output:
    OUT_DIR = args.output
else:
    OUT_DIR = os.path.join('outputs', 'inference')
os.makedirs(OUT_DIR, exist_ok=True)

model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(
    pretrained=False, num_classes=91
)

model.roi_heads.box_predictor.cls_score = nn.Linear(in_features=1024, out_features=len(class_names), bias=True)
model.roi_heads.box_predictor.bbox_pred = nn.Linear(in_features=1024, out_features=len(class_names)*4, bias=True)
model.roi_heads.mask_predictor.mask_fcn_logits = nn.Conv2d(256, len(class_names), kernel_size=(1, 1), stride=(1, 1))

# initialize the model
try:
    # Try loading with weights_only=True first (safer)
    ckpt = torch.load(args.weights, weights_only=True)
except Exception:
    # Fall back to weights_only=False if needed
    ckpt = torch.load(args.weights, weights_only=False)

model.load_state_dict(ckpt['model'])
# set the computation device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# load the modle on to the computation device and set to eval mode
model.to(device).eval()
print(model)

# transform to convert the image to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])

image_paths = glob.glob(os.path.join(args.input, '*.jpg'))
for image_path in image_paths:
    print(image_path)
    image = Image.open(image_path)
    # keep a copy of the original image for OpenCV functions and applying masks
    orig_image = image.copy()
    
    # transform the image
    image = transform(image)
    # add a batch dimension
    image = image.unsqueeze(0).to(device)
    
    masks, boxes, labels = get_outputs(image, model, args.threshold)
    
    result = draw_segmentation_map(orig_image, masks, boxes, labels, args)
    
    # visualize the image
    if args.show:
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 8))
            plt.imshow(cv2.cvtColor(np.array(result), cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.title('Segmented image')
            plt.show()
        except Exception as e:
            print(f"Warning: Could not display image: {e}")
            print("Running in headless mode - images will only be saved to disk")
    
    # set the save path
    save_path = f"{OUT_DIR}/{image_path.split(os.path.sep)[-1].split('.')[0]}.jpg"
    cv2.imwrite(save_path, result)