# Third-party imports
import torch
import torch.nn as nn


class SimpleBC(nn.Module):
    """Behavior Cloning MLP policy."""

    def __init__(self, input_dim=16, output_dim=12):
        super(SimpleBC, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, output_dim) 
        )
    
    def forward(self, x):
        return self.net(x)
    

class SimpleBC2(nn.Module):
    """Lighter Behavior Cloning MLP policy as in SAC"""

    def __init__(self, input_dim=30, output_dim=12):
        super(SimpleBC2, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, output_dim) 
        )
    
    def forward(self, x):
        return self.net(x)