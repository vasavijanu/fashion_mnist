import torch
import torch.nn as nn

class CNN(nn.Module):
   #cnn 

    def __init__(self):
        super(CNN, self).__init__()

        # 🔹 Convolutional feature extractor
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # Output: 32x28x28
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Output: 32x14x14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # Output: 64x14x14
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # Output: 64x7x7
        )

        # 🔹 Fully connected classifier
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten for FC layer
        x = self.fc_layers(x)
        return x
