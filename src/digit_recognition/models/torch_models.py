from torch import nn


class CNN(nn.Module):
    def __init__(self, compact=True, width=None):
        super().__init__()
        first = width if width is not None else (8 if compact else 16)
        second, hidden = first * 2, first * 4
        self.features = nn.Sequential(
            nn.Conv2d(1, first, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(first, second, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(second * 7 * 7, hidden), nn.ReLU(), nn.Linear(hidden, 10))

    def forward(self, x):
        return self.classifier(self.features(x))
