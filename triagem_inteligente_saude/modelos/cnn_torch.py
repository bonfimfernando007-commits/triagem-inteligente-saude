"""CNN PyTorch: conv16 → pool → conv32 → pool → flatten → dense32 → dropout → 1."""
import torch
from torch import nn
class CNNTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,3,padding=1)
        self.pool=nn.MaxPool2d(2)
        self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.dense=nn.Linear(32*7*7,32)
        self.dropout=nn.Dropout(0.2)
        self.saida=nn.Linear(32,1)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1:]!=(1,28,28):
            raise ValueError('Entrada esperada (N,1,28,28)')
        x=self.pool(torch.relu(self.conv1(x)))
        x=self.pool(torch.relu(self.conv2(x)))
        x=x.reshape(x.size(0),-1)
        x=self.dropout(torch.relu(self.dense(x)))
        return self.saida(x).squeeze(1)
