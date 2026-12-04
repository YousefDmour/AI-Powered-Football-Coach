"""Small scratch CNN for measured ball-candidate patches; not a detector."""
import torch
from torch import nn

class BallPatchClassifier(nn.Module):
    def __init__(self):
        super().__init__();blocks=[];channels=3
        for width in (24,48,96,128):
            blocks.extend([nn.Conv2d(channels,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(inplace=True),nn.MaxPool2d(2)])
            channels=width
        self.features=nn.Sequential(*blocks)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(128*9,64),nn.ReLU(inplace=True),nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,x):return self.head(self.features(x)).squeeze(1)

def tensor_patches(patches,device):
    return torch.as_tensor(patches,device=device).permute(0,3,1,2).contiguous().float()/127.5-1
