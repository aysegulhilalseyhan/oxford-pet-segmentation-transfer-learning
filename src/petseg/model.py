import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18,ResNet18_Weights


class ConvBlock(nn.Module):
    def __init__(self,in_channels: int,out_channels: int):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv2d(in_channels,out_channels,3,padding=1,bias=False),
            nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True),
            nn.Conv2d(out_channels,out_channels,3,padding=1,bias=False),
            nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True),
        )
    def forward(self,x): return self.layers(x)


class ResNet18UNet(nn.Module):
    """ResNet18 encoder with a four-stage U-Net-style decoder and one mask logit channel."""
    def __init__(self,pretrained: bool):
        super().__init__()
        weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        encoder=resnet18(weights=weights)
        self.conv1,self.bn1,self.relu,self.maxpool=encoder.conv1,encoder.bn1,encoder.relu,encoder.maxpool
        self.layer1,self.layer2,self.layer3,self.layer4=encoder.layer1,encoder.layer2,encoder.layer3,encoder.layer4
        self.dec14=ConvBlock(512+256,256)
        self.dec28=ConvBlock(256+128,128)
        self.dec56=ConvBlock(128+64,64)
        self.dec112=ConvBlock(64+64,64)
        self.head=nn.Conv2d(64,1,kernel_size=1)
    def forward(self,x):
        input_size=x.shape[-2:]
        s112=self.relu(self.bn1(self.conv1(x)))       # B x 64 x 112 x 112
        s56=self.layer1(self.maxpool(s112))           # B x 64 x 56 x 56
        s28=self.layer2(s56)                          # B x 128 x 28 x 28
        s14=self.layer3(s28)                          # B x 256 x 14 x 14
        z=self.layer4(s14)                            # B x 512 x 7 x 7
        z=F.interpolate(z,size=s14.shape[-2:],mode="bilinear",align_corners=False)
        z=self.dec14(torch.cat([z,s14],dim=1))
        z=F.interpolate(z,size=s28.shape[-2:],mode="bilinear",align_corners=False)
        z=self.dec28(torch.cat([z,s28],dim=1))
        z=F.interpolate(z,size=s56.shape[-2:],mode="bilinear",align_corners=False)
        z=self.dec56(torch.cat([z,s56],dim=1))
        z=F.interpolate(z,size=s112.shape[-2:],mode="bilinear",align_corners=False)
        z=self.dec112(torch.cat([z,s112],dim=1))
        z=F.interpolate(z,size=input_size,mode="bilinear",align_corners=False)
        return self.head(z)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
