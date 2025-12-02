import torch
import torch.nn as nn

# input size 32x32 pixels

# subsampling (pooling layer basically) layer s2: i/p (28x28x6) => o/p (14x14x6); 6 feature maps, filter size 2,
# padding = 0, stride = 2, 12 params, 5.88k connections

# subsampling layer s4: i/p (10x10x16) => o/p (5x5x16); 16 feature maps, filter size 2,
# padding = 0, stride = 2, 32 params, 2.744k connections 

# output layer: i/p (84) => o/p (10); 10 RBF units for digit classes 0-9,

class Lenet(nn.Module):
    def __init__(self):
        super(Lenet, self).__init__()
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool2d(kernel_size=(2,2),stride=(2,2))

        # conv layer c1: i/p (32x32x1) => o/p (28x28x6); 6 feature maps, filter size 5,
        # padding = 0, stride = 1, 156 params, 117.6k connections
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=(5,5), stride=(1,1), padding=(0,0))

        # conv layer c3: i/p (14x14x6) => o/p (10x10x16); 16 feature maps, filter size 5,
        # padding = 0, stride = 1, 1.516k params, 151.6k connections
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=(5,5), stride=(1,1), padding=(0,0))

        # conv layer c5: i/p (5x5x16) => o/p (1x1x120); 120 feature maps, filter size 5,
        # fully connected to all s4 maps, padding = 0, stride = 1, 48k params, 48k connections      
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=(5,5), stride=(1,1), padding=(0,0))

        # fully connected layer f6: i/p (120) => o/p (84); 84 units, fully connected to c5, 10.164k params 
        self.linear1 = nn.Linear(120, 84)

        # output layer: i/p (84) => o/p (10); 10 RBF units for digit classes 0-9,
        self.linear2 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))
        x = self.pool(x)

        x = self.relu(self.conv3(x)) # num examples x 120 x 1 x 1 => num example x 120
        x = x.reshape(x.shape[0], -1)

        x = self.relu(self.linear1(x))
        x = self.linear2(x)

        return x
    

x = torch.randn(64, 1, 32, 32)
model = Lenet()
print(model(x).shape) 
# output is torch.Size([64, 10])




