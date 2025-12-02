# LeNet

<img width="952" height="480" alt="image" src="https://github.com/user-attachments/assets/6654c6f2-d4a6-477b-bdc7-c8fadcf3c0c8" />

---
input size 32x32 pixels  

conv layer c1: i/p (32x32x1) => o/p (28x28x6); 6 feature maps, filter size 5,  
padding = 0, stride = 1, 156 params, 117.6k connections  

conv layer c2: i/p (14x14x6) => o/p (10x10x16); 16 feature maps, filter size 5,  
padding = 0, stride = 1, 1.516k params, 151.6k connections 

conv layer c3: i/p (5x5x16) => o/p (1x1x120); 120 feature maps, filter size 5,  
fully connected to all s4 maps, padding = 0, stride = 1, 48k params, 48k connections 

fully connected layer f6: i/p (120) => o/p (84); 84 units, fully connected to c5,  
10.164k params  

output layer: i/p (84) => o/p (10); 10 RBF units for digit classes 0-9,  