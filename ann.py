import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvisiob import datasets, transforms

#initialize device for training

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"using {device} device")

#defining CLASS
class NeuralNetwork(nn.Module):
  def __init__(self):
    super().__init()
    self.flatten = nn.Flatten()
    self.linear_relu_stack = nn.Sequential(
        nn.Linear(28*28, 512),
        nn.ReLU(),
        nn.Linear(512,512),
        nn.ReLU(),
        nn.Linear(512,10),
    )

  def forward(self,x):
    x = self.flatten(x)
    logits = self.linear_relu_stack(x)
    return logits
    
#creating a instance of NeuralNetwork
model = NeuralNetwork().to(device)
print(model)
