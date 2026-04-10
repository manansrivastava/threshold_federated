import torch
import torch.nn as nn

class FLModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Shared Body
        self.body = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # Personalized Head
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = self.body(x)
        x = self.head(x)
        return x