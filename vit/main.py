import torch
import torch.nn as nn #neural network modules, loss funcs
import torch.optim as optim #optimisation algos
import torch.nn.functional as F #all functions that dont have any params
from torch.utils.data import DataLoader #dataset management
import torchvision.datasets as datasets #for mnist dataset
import torchvision.transforms as transforms #transformations to perform on dataset

# transforming PIL to Tensor format
transformation_operation = transforms.Compose([transforms.ToTensor()])

# importing MNIST dataset
train_dataset = datasets.MNIST(root="neural_net/dataset",train = True, download=True, transform=transformation_operation)
val_dataset = datasets.MNIST(root="neural_net/dataset",train = False, download=True, transform=transformation_operation)

# variables 
batch_size = 64
num_classes = 10
num_channels = 1
img_size = 28
patch_size = 7
num_patches = (img_size // patch_size)**2
embedding_dim = 64 
attention_heads = 4  
transformer_blocks = 4 # defined as "L x" in the paper
mlp_hidden_nodes = 128 # size to which input is scaled, the higher the more "enriched" it is
learning_rate = 0.001
epochs = 5

# dataset batches
train_loader = DataLoader(train_dataset, shuffle=True, batch_size = batch_size)
val_loader = DataLoader(val_dataset, shuffle=True, batch_size = batch_size)

class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        # this outputs (64, 1, 28, 28) -> (64, 1, 4, 4) -> (64, 1, 16)
        self.patch_embed = nn.Conv2d(num_channels, embedding_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.patch_embed(x) # converts (64, 1, 28, 28) to. (64, 64, 4, 4)
        x = x.flatten(2) # 4 x 4 has to become 16 linear embeddings; (64, 64, 16)
        # 64 batches, each with 16 patches, each patch a 64 dimensional embedding
        # (64, 64, 16) be converted to (64, 16, 64) 
        x = x.transpose(1,2)  
        
        return x
    

class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.layer_norm2 = nn.LayerNorm(embedding_dim)
        self.multihead_attention = nn.MultiheadAttention(embedding_dim, attention_heads, batch_first=True) # batch_first = True made a big difference
        self.mlp = nn.Sequential(nn.Linear(embedding_dim, mlp_hidden_nodes), nn.GELU(), nn.Linear(mlp_hidden_nodes, embedding_dim))

    def forward(self, x):
        residual1 = x
        x = self.layer_norm1(x)
        x = self.multihead_attention(x, x, x)[0]
        x = x + residual1
        
        residual2 = x
        x = self.layer_norm2(x)
        x = self.mlp(x)
        x = x + residual2
        
        return x
    

class MLP_Head(nn.Module):
    # 64 dimensional -> 10 output channel
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embedding_dim) 
        self.mlp_head = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        x = self.layer_norm1(x)
        x = self.mlp_head(x)
        
        return x


class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = PatchEmbedding()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim)) # [CLASS] token, learnable parameter
        self.position_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embedding_dim)) # learnable parameter
        self.transformer_blocks = nn.Sequential(*[TransformerEncoder() for _ in range(transformer_blocks)])
        self.mlp_head = MLP_Head()

    def forward(self, x):
        x = self.patch_embedding(x)
        B = x.size(0)
        class_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((class_tokens, x), dim=1)
        x = x + self.position_embedding
        x = self.transformer_blocks(x)
        x = x[:,0]
        x = self.mlp_head(x)
        
        return x
    

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = VisionTransformer().to(device)
optimiser = torch.optim.Adam(model.parameters(), lr = learning_rate)
criterion = nn.CrossEntropyLoss()

# training loop boring code
for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct_epoch = 0
    total_epoch = 0
    
    print(f"\nEpoch {epoch+1}")
    for batch_idx, (images, labels) in enumerate(train_loader):
        
        images, labels = images.to(device), labels.to(device)
        optimiser.zero_grad()
        outputs = model(images)
        
        loss = criterion(outputs, labels)
        loss.backward()
        optimiser.step()
        
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct = (preds == labels).sum().item()
        accuracy = 100.0 * correct / labels.size(0)
        
        correct_epoch += correct
        total_epoch += labels.size(0)

        if batch_idx % 100 == 0:
            print(f"Batch {batch_idx+1:3d}: Loss = {loss.item():.4f}, Accuracy = {accuracy:.2f}%")
        
    epoch_acc = 100 * correct_epoch / total_epoch
    print(f"==> epoch {epoch+1} summary: total loss = {total_loss:.4f}, accuracy = {epoch_acc:.2f}%")
