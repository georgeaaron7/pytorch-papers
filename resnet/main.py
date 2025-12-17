import torch
import torch.nn as nn

## input 224 x 224 x 3
class BottleNeck(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(BottleNeck, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        bottleneck_channels = out_channels // 4

        self.conv1 = nn.Conv2d(in_channels, bottleneck_channels, kernel_size = 1, padding=0, stride=1,bias=False) # 56 x 56 x 64
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)
        self.conv2 = nn.Conv2d(bottleneck_channels, bottleneck_channels, padding=1, stride=stride, bias=False, kernel_size=3) # 56 x 56 x 64
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)
        self.conv3 = nn.Conv2d(bottleneck_channels, out_channels, kernel_size = 1, padding=0, stride=1, bias=False) # 56 x 56 x 256
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # deciding what the shortcut is
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = None

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual_connection = x

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))

        if self.shortcut is not None:
            residual_connection = self.shortcut(residual_connection)

        x += residual_connection
        x = self.relu(x)
        return x
        

class ResNet50(nn.Module):
    def __init__(self):
        super(ResNet50, self).__init__()
        self.c1 = nn.Sequential(
            nn.Conv2d(kernel_size=7, stride=2, in_channels=3, padding=3, out_channels=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.c2 = nn.Sequential(
            BottleNeck(64, 256, stride=1),
            BottleNeck(256, 256, stride=1),
            BottleNeck(256, 256, stride=1),
        )

        self.c3 = nn.Sequential(
            BottleNeck(256, 512, stride=2),  
            BottleNeck(512, 512, stride=1),
            BottleNeck(512, 512, stride=1),
            BottleNeck(512, 512, stride=1),
        )

        self.c4 = nn.Sequential(
            BottleNeck(512, 1024, stride=2),
            BottleNeck(1024, 1024, stride=1),
            BottleNeck(1024, 1024, stride=1),
            BottleNeck(1024, 1024, stride=1),
            BottleNeck(1024, 1024, stride=1),
            BottleNeck(1024, 1024, stride=1),
        )

        self.c5 = nn.Sequential(
            BottleNeck(1024, 2048, stride=2),
            BottleNeck(2048, 2048, stride=1),
            BottleNeck(2048, 2048, stride=1),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1,1)) # output is 1 x 1 x 2048
        
        self.fc = nn.Linear(2048, 1000) # fc layer with 1000 class output for imagenet dataset

    def forward(self,x):
        x = self.c1(x)
        x = self.c2(x)
        x = self.c3(x)
        x = self.c4(x)
        x = self.c5(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# verifying
from thop import profile

model = ResNet50()
model.eval()
a = torch.randn([1, 3, 224, 224])
x = model(a).shape

macs, params = profile(model, inputs=(a,), verbose=False)
print(f"MACs: {macs/1e9:.2f} G")
print(f"Params: {params/1e6:.2f} M")
print("Output Tensor size:", x)

"""
Output: 
    MACs: 4.13 G
    Params: 25.56 M
    Output Tensor size: torch.Size([1, 1000])
"""