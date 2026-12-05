import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, residual=False, circular_padding=False, cat=True):
        super(CNN, self).__init__()
        self.name = 'cnn'
        self.residual = residual
        self.cat = cat

        self.Conv1 = conv_block(ch_in=in_channels, ch_out=32)
        self.Conv2 = conv_block(ch_in=32, ch_out=64)
        self.Conv3 = conv_block(ch_in=64, ch_out=128)
        self.Conv4 = conv_block(ch_in=128, ch_out=128)
        self.Conv5 = conv_block(ch_in=192, ch_out=96)
        self.Conv6 = conv_block(ch_in=128, ch_out=64)
        self.Conv7 = conv_block(ch_in=64, ch_out=32)
        self.Conv_1x1 = nn.Conv2d(in_channels=32, out_channels=out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        cat_dim = 1
        input = x

        x1 = self.Conv1(input)
        x2 = self.Conv2(x1)
        x3 = self.Conv3(x2)
        x4 = self.Conv4(x3)
        if self.cat:
            x4 = torch.cat((x4, x2), dim=cat_dim)
        x5 = self.Conv5(x4)
        if self.cat:
            x5 = torch.cat((x5, x1), dim=cat_dim)
        x6 = self.Conv6(x5)
        x7 = self.Conv7(x6)
        out = self.Conv_1x1(x7)

        out = out+x if self.residual else out

        return out

class conv_1_block(nn.Module):
    def __init__(self, ch_in, ch_out, circular_padding=False):
        super(conv_1_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=1, padding=0, bias=True,
                      padding_mode='circular' if circular_padding else 'zeros'),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class conv_1_k_block(nn.Module):
    def __init__(self, ch_in, ch_out, circular_padding=False):
        super(conv_1_k_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=(3, 1), stride=1, padding=(1, 0), bias=True,
                      padding_mode='circular' if circular_padding else 'zeros'),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class conv_block(nn.Module):
    def __init__(self, ch_in, ch_out, circular_padding=False):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True,
                      padding_mode='circular' if circular_padding else 'zeros'),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x
