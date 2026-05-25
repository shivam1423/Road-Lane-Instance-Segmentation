import torch
import torchvision
import cv2
import argparse
import numpy as np
import torch.nn as nn
import os
import time

from PIL import Image
from infer_utils import draw_segmentation_map, get_outputs
from torchvision.transforms import transforms as transforms
from class_names import INSTANCE_CATEGORY_NAMES as class_names

# Set environment for Colab
os.environ['OPENCV_IO_BACKEND'] = 'opencv-python'

parser = argparse.ArgumentParser()
parser.add_argument(
    '-i', 
    '--input', 
    default='input/inference_data/video_1.mp4', 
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
parser.add_argument(
    '--max-frames',
    type=int,
    default=None,
    help='maximum number of frames to process (useful for testing)'
)
args = parser.parse_args()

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
    ckpt = torch.load(args.weights, weights_only=True)
except Exception:
    ckpt = torch.load(args.weights, weights_only=False)

model.load_state_dict(ckpt['model'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device).eval()

transform = transforms.Compose([
    transforms.ToTensor()
])

cap = cv2.VideoCapture(args.input)
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
frame_fps = int(cap.get(5))
save_name = args.input.split(os.path.sep)[-1].split('.')[0]

out = cv2.VideoWriter(
    f"{OUT_DIR}/{save_name}.mp4", 
    cv2.VideoWriter_fourcc(*'mp4v'), frame_fps, 
    (frame_width, frame_height)
)

frame_count = 0
total_fps = 0
max_frames = args.max_frames

while (cap.isOpened()):
    ret, frame = cap.read()
    if ret:
        # Check if we've reached max frames (useful for testing)
        if max_frames and frame_count >= max_frames:
            break
            
        image = frame
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        orig_image = image.copy()
        
        image = transform(image)
        image = image.unsqueeze(0).to(device)
        
        start_time = time.time()
        masks, boxes, labels = get_outputs(image, model, args.threshold)
        end_time = time.time()
        
        fps = 1 / (end_time - start_time)
        total_fps += fps
        frame_count += 1
        
        print(f"Frame {frame_count}, FPS: {fps:.1f}")
        
        result = draw_segmentation_map(orig_image, masks, boxes, labels, args)
        cv2.putText(
            result,
            text=f"{fps:.1f} FPS",
            org=(15, 25),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=(0, 0, 255),
            thickness=2,
            lineType=cv2.LINE_AA
        )
        
        out.write(result)
        
        # Colab-compatible visualization
        if args.show:
            try:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(15, 8))
                plt.imshow(cv2.cvtColor(np.array(result), cv2.COLOR_BGR2RGB))
                plt.axis('off')
                plt.title(f'Frame {frame_count} - FPS: {fps:.1f}')
                plt.show()
            except Exception as e:
                print(f"Warning: Could not display frame: {e}")
    else:
        break

cap.release()
out.release()

# Don't call cv2.destroyAllWindows() in Colab
# cv2.destroyAllWindows()

avg_fps = total_fps / frame_count
print(f"Average FPS: {avg_fps:.3f}")
print(f"Processed {frame_count} frames")
print(f"Output saved to: {OUT_DIR}/{save_name}.mp4")