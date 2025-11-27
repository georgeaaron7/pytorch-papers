import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"

b = torch.diag(torch.ones(3))
b = torch.rand((3,3))
b = torch.eye(3,3)
b = torch.linspace(start=0.1, end=1, steps=10)
# print(b)

tensor = torch.arange(4)
# print(tensor.bool())
# print(tensor.short())
# print(tensor.float())

import numpy as np
np_array = np.zeros((5,5))
tensor = torch.from_numpy(np_array)
print(tensor)