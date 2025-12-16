import torch
import torch.nn as nn

## input 224 x 224 x 3
'''
bottleneck = input -> 1x1 conv -> 3x3 conv -> 1x1 conv -> add residual connection -> relu
    conv1 -> maxpool -> stage 2 (3 bottleneck) -> stage 3 (4 bottlenec) -> 
    stage 4 (23) -> stage 5 (3) -> global avg -> FC
- conv1: 7x7 conv, stride=2, 64 filters. (224 x 224 x 3 → 112 x 112 x 64)
- maxpool: 3x3, stride=2. (112 x 112 x 64) -> (56 x 56 x 64)
- stage2(conv2_x): 

'''

class BottleNeck(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(BottleNeck, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        bottleneck_channels = out_channels // 4

        self.conv1 = nn.Conv2d(in_channels, bottleneck_channels, kernel_size = 1, padding=0, stride=1) # 56 x 56 x 64
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)
        self.conv2 = nn.Conv2d(bottleneck_channels, bottleneck_channels, padding=1, stride=stride) # 56 x 56 x 64
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)
        self.conv3 = nn.Conv2d(bottleneck_channels, out_channels, kernel_size = 1, padding=0, stride=1) # 56 x 56 x 256
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU(inplace=True)


    def forward(self, x):
        residual_connection = x

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))

        if residual_connection.shape != x.shape:
            residual_connection = self.shortcut(residual_connection)

        x += residual_connection
        x = self.relu(x)
        return x
        

class ResNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels


    def forward(x):
        pass