"""Reusable prediction utilities for the local RetinaGuard prototype."""
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from .data import IMAGENET_MEAN, IMAGENET_STD
from .lightning_modules import DRGradingModule, SegmentationModule
from .uncertainty import mc_dropout_predict

GRADE_NAMES=["No DR","Mild","Moderate","Severe NPDR","Proliferative DR"]
LESION_COLORS=np.asarray([[0,0,0],[255,65,65],[255,195,0],[30,210,190]],dtype=np.uint8)


def load_grading_model(checkpoint, device=None):
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module=DRGradingModule.load_from_checkpoint(checkpoint,pretrained=False,class_weights=None,map_location="cpu")
    model=module.model.to(device).eval()
    return model,device


def load_segmentation_model(checkpoint, device=None):
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module=SegmentationModule.load_from_checkpoint(checkpoint,map_location="cpu")
    model=module.model.to(device).eval()
    return model,device


def preprocess(image: Image.Image, image_size=224):
    transform=T.Compose([T.Resize((image_size,image_size)),T.ToTensor(),T.Normalize(IMAGENET_MEAN,IMAGENET_STD)])
    return transform(image.convert("RGB")).unsqueeze(0)


def predict_grading(model, image: Image.Image, device, image_size=224, mc_samples=20):
    x=preprocess(image,image_size).to(device)
    result=mc_dropout_predict(model,x,n_samples=mc_samples)
    probs=result["probabilities"][0].cpu().numpy()
    score={GRADE_NAMES[i]:float(probs[i]) for i in range(5)}
    uncertainty={"predictive_entropy":float(result["predictive_entropy"][0].cpu()),
                 "mutual_information":float(result["mutual_information"][0].cpu())}
    return score,uncertainty


def predict_lesion_overlay(model, image: Image.Image, device, image_size=512, alpha=0.42):
    original=image.convert("RGB")
    x=preprocess(original,image_size).to(device)
    with torch.inference_mode(): mask=model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
    mask_img=Image.fromarray(mask,mode="L").resize(original.size,Image.Resampling.NEAREST)
    mask=np.asarray(mask_img)
    base=np.asarray(original,dtype=np.float32)
    colour=LESION_COLORS[mask].astype(np.float32)
    active=(mask>0)[...,None]
    blended=np.where(active,base*(1-alpha)+colour*alpha,base).clip(0,255).astype(np.uint8)
    return Image.fromarray(blended)
