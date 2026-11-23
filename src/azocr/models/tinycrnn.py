import torch.nn as nn

class SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )
        self.residual = in_channels == out_channels and tuple(stride) == (1, 1)

    def forward(self, x):
        return x + self.layers(x) if self.residual else self.layers(x)

class TinyCRNN(nn.Module):
    def __init__(self, classes, height, channels, strides, hidden, layers=1, dropout=0.1):
        super().__init__()
        self.stride = 1
        blocks = [nn.Conv2d(1, channels[0], 3, 1, 1, bias=False), nn.BatchNorm2d(channels[0]), nn.ReLU(inplace=True)]
        final_height = height
        for in_channels, out_channels, stride in zip(channels, channels[1:], strides):
            blocks.append(SeparableBlock(in_channels, out_channels, stride))
            final_height = (final_height - 1) // stride[0] + 1
            self.stride *= stride[1]
        last = channels[-1]
        blocks += [nn.Conv2d(last, last, (final_height, 1), groups=last, bias=False),
                   nn.BatchNorm2d(last), nn.ReLU(inplace=True)]
        self.backbone = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.GRU(last, hidden, num_layers=layers, bidirectional=True, batch_first=True) if layers else None
        self.context = None if layers else nn.Sequential(
            nn.Conv1d(last, hidden * 2, 3, 1, 1, bias=False), nn.BatchNorm1d(hidden * 2), nn.ReLU(inplace=True),
            nn.Conv1d(hidden * 2, hidden * 2, 3, 1, 1, bias=False), nn.BatchNorm1d(hidden * 2), nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(hidden * 2, classes)

    def forward(self, x):
        features = self.backbone(x).squeeze(2)
        if self.rnn is None:
            return self.head(self.context(self.dropout(features)).permute(0, 2, 1))
        features, _ = self.rnn(self.dropout(features.permute(0, 2, 1)))
        return self.head(features)

def build_model(config, classes, height):
    return TinyCRNN(classes, height, config["channels"], config["strides"], config["hidden"],
                    config["layers"], config["dropout"])
