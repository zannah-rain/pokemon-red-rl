import torch
import torch.nn as nn


class Convolution(torch.nn.Module):
    # Convolutional layer which doesn't change the shape of the input except in terms of number of channels
    def __init__(self,
                 input_channels: int,
                 output_channels: int,
                 kernel_size: int,
                 activation_function: nn.Module):
        assert (kernel_size - 1) % 2 == 0

        super().__init__()

        self.conv = nn.Conv2d(in_channels=input_channels, 
                              out_channels=output_channels, 
                              kernel_size=(kernel_size, kernel_size), 
                              padding=int((kernel_size - 1) / 2))
        self.activation = activation_function

    def forward(self, x):
        x = self.conv(x)
        x = self.activation(x)
        return x
