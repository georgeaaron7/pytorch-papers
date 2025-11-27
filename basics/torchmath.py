import torch

x = torch.tensor([1,2,3])
y = torch.tensor([4,5,6])

z1 = torch.empty(3)
torch.add(x,y,out=z1)
# print(z1)

z = x + y
z = x - y
print(z.dtype)

# does element wise division
z = torch.true_divide(x,y)

# inplace operations
t = torch.zeros(3)
t.add_(x) # more computational efficient, anything with _ 

# exponent, element wise
z = x.pow(2)
z = x ** 2
print(z)

# simple comparision 
z = x > 0
print(z)

# matrix multiplication
x1 = torch.rand((2,5))
x2 = torch.rand((5,3))

# one way of multiplying
x3 = torch.mm(x1,x2)
# another way of multiply
x3 = x1.mm(x2)

# matrix exponentiation
matrix_exp = torch.randn(5,5)
matrix_exp.matrix_power(3)
print(matrix_exp)

# element wise multiplication
z = x * y
print(z)

# dot product
z = torch.dot(x,y)
print(z)

# batch matrix multiplication
batch = 32
n = 10
m = 20
p = 30
tensor1 = torch.rand((batch,n,m))
tensor2 = torch.rand((batch,n,p))
# out_bnm = torch.bmm(tensor1, tensor2) # (batc, n, p)

# broadcasting
x1 = torch.rand((5,5))
x2 = torch.rand((1,5)) # row gets expanded to match size
z = x1 - x2
# doesn't make sense mathematically but it will copy 
# across all the rows and then perform element wise calculations

# other operations
sum_x = torch.sum(x,dim=0)
values, indices = torch.max(x,dim=0)
values, indicies = torch.min(x,dim=0)
# abs_x = torch.abs(x, dim=0)
z = torch.argmax(x,dim=0)
print(z)

# clamp function with min and max args to control values
