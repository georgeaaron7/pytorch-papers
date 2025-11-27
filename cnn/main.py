import torch
import torch.nn as nn #neural network modules, loss funcs
import torch.optim as optim #optimisation algos 
import torch.nn.functional as F #all functions that dont have any params 
from torch.utils.data import DataLoader #dataset management
import torchvision.datasets as datasets #for mnist dataset
import torchvision.transforms as transforms #transformations to perform on dataset

class CNN(nn.Module):
    # in_channel = 1 is for BlackNwhite pictures, for colour it'll be 3 representing RGB
    def __init__(self,in_channel = 1, num_classes = 10):
        super(CNN, self).__init__()
        # same convolution
        self.conv1 = nn.Conv2d(in_channels = 1, out_channels=8, kernel_size=(3,3), stride=(1,1), padding=(1,1))
          