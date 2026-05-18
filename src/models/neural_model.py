import torch
import torch.nn as nn
import torch.optim as optim

class NeuralModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)
    
def get_neural_model(input_size):
    model = NeuralModel(input_size)
    return model