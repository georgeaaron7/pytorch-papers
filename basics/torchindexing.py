import torch

batch_size = 10
features = 25
x = torch.rand((batch_size, features))

print(x[0].shape)
print(x[:,0].shape)

print(x[2, 0:10]) # prints all on 3rd row 0 -> 9

x = torch.arange(10)
indices = [2,5,8]
print(x[indices])

x = torch.rand(3,5)
rows = torch.tensor([1,0])
cols = torch.tensor([4,2])
print(x[rows, cols].shape)

x = torch.arange(10)
print(torch.where(x>5, x, x*2))
print(torch.tensor([0,0,1,1,2,3,3,4]).unique())

# tensor reshaping