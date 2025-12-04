import torch
import torch.nn as nn
import torchvision.transforms.functional as tf

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv_out = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1), # same conv
            nn.ReLU(inplace=True), 
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1), # same conv
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv_out(x)


class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownSample, self).__init__()
        # do convolution and take output 
        # one part of output is passed as residual connection, other goes as max pooling
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)
        down = self.pool(skip)
        return skip, down
     

class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpSample, self).__init__()
        self.up = nn.ConvTranspose2d(in_channels,in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x1, x2], 1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(UNet, self).__init__()
        # this will return residual connection and conv output
        self.conv1 = DownSample(in_channels, 64)
        self.conv2 = DownSample(64, 128)
        self.conv3 = DownSample(128, 256)
        self.conv4 = DownSample(256, 512)
        
        self.bottleneck = DoubleConv(512, 1024)
        
        self.up1 = UpSample(1024, 512)
        self.up2 = UpSample(512, 256)
        self.up3 = UpSample(256, 128)
        self.up4 = UpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        skip1, down1 = self.conv1(x)
        skip2, down2 = self.conv2(down1)
        skip3, down3 = self.conv3(down2)
        skip4, down4 = self.conv4(down3)

        bottle_neck_op = self.bottleneck(down4)

        up_conv1 = self.up1(bottle_neck_op, skip4)
        up_conv2 = self.up2(up_conv1, skip3)
        up_conv3 = self.up3(up_conv2,skip2)
        up_conv4 = self.up4(up_conv3, skip1)
        
        out = self.out(up_conv4)
        return out

if __name__ == "__main__":
    unet = UNet(1,10)
    x = torch.randn([1, 1, 32, 32])
    output = unet(x)
    print(output.size())
    # output: torch.Size([1, 10, 576, 576])