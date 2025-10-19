import torch
import torch.nn as nn
from convolution import Convolution


# TODO: Trial dropping out kernel sizes (eg: Have a 7x7 kernel, but dropout determines whether 3x3, 5x5 or 7x7 are actually used at any point)
# TODO: Trial skip connection ideas: With/Without weights & biases for each, further/less far (symmetric for decoders!?), skipping only a subset of the features over (so some are deeper, some less deep!?)
# TODO: Could some combination of attention & skip layer stuff allow the network to learn how to best organise itself? (Eg: Attention used to choose which kernel to use or something?)
# TODO: Actually implement this
class ImageInputProcessor(torch.nn.Module):

    def __init__(self,
                 normalise_channels_across_batch: bool,
                 input_channels: int,
                 input_width: int,
                 input_height: int,
                 output_features: int,
                 activation_function: nn.Module,
                 n_layers: int):
        self.activation_function = activation_function
        
        self.layers = list()

        if normalise_channels_across_batch:
            self.layers.append(nn.BatchNorm2d(input_channels))

        for i in range(n_layers):
            self.layers.append(Convolution(input_channels=50, output_channels=50, kernel_size=3, activation_function=self.activation_function))

            # Reduce size by half for each new layer
            if i < n_layers - 1:
                self.layers.append(nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)))
