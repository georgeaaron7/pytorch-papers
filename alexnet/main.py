import torch
import torch.nn as nn

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from util import train_model_cifar10

class AlexNet(nn.Module):
    def __init__(self, num_classes = 1000):
        super().__init__()
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=(11,11),stride=4, padding=0)
        self.conv2 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=(5,5), stride=1, padding=2)
        self.conv3 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=(3,3), stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=(3,3), stride=1, padding=1)
        self.conv5 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=(3,3), stride=1, padding=1)
        
        self.fc1 = nn.Linear(9216, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)

        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2)
        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(5, k=2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.max_pool(self.lrn(self.relu(self.conv1(x))))
        x = self.max_pool(self.lrn(self.relu(self.conv2(x))))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.relu(self.max_pool(self.conv5(x)))
        x = torch.flatten(x, 1)

        x = self.relu(self.dropout(self.fc1(x)))
        x = self.relu(self.dropout(self.fc2(x)))
        x = self.fc3(x)
        return x
        

alexnet = AlexNet(1000)
x = torch.randn([1, 3, 228, 228])
print(alexnet(x).shape)
# output: torch.Size([1, 1000])

# alexnet uses (228x228), cifar is only 32x32. upscaling required
# if __name__ == "__main__":
#     alexnet = AlexNet(1000)
#     train_model_cifar10(alexnet, epochs=5, batch_size=128, resize_shape=(64, 64), data_fraction=0.1)
    