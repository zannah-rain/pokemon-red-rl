import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from convolution import Convolution
from dataclasses import dataclass
from typing import Any, List


@dataclass
class InternalNetworkState:
    lstm_hidden_state: torch.Tensor
    lstm_cell_state: torch.Tensor

    def copy(self) -> "InternalNetworkState":
        return InternalNetworkState(self.lstm_hidden_state.clone(), self.lstm_cell_state.clone())


@dataclass
class NetworkState:
    state: torch.Tensor
    internal_network_state: InternalNetworkState


@dataclass
class IntermediateResults:
    initial_embedding: torch.Tensor
    initial_encoding: torch.Tensor
    shallow_internal_state: torch.Tensor
    deep_internal_state: torch.Tensor

@dataclass
class NamedNetworkOutputs:
    name: str
    short_name: str
    weight: float
    abs_error_estimation_weight: float = 2.0
    train_weight: float = 1.0
    train_abs_error_estimation_weight: float = 1.0

# TODO: Train outputs across many possible values of gamma simultaneously, short term patterns should be easier to learn and the features developed for them should help with longer term predictions
# Shorter term predictions should also be more stable, helping with overall learning stability
# Potentially just the score from the highest gamma should be used for action selection, but all gammas should be trained.
# Error approximations can also be learned for each gamma separately, and these can be used to guide exploration more effectively across different time scales as they're expected to eventually shrink to 0

@dataclass
class NetworkOutputs:
    total_score_prediction: torch.Tensor  # The weighted sum of all the outputs
    outputs_list: List[torch.Tensor]  # The individual outputs
    outputs_abs_error_estimation_list: List[torch.Tensor]  # The individual absolute error estimations (Taking best option from next action)
    outputs_info: List[NamedNetworkOutputs]

    @property
    def total_outputs_weight(self) -> float:
        return sum([output_info.weight + output_info.abs_error_estimation_weight for output_info in self.outputs_info])
    
    @property
    def total_train_weight(self) -> float:
        return sum([output_info.train_weight + output_info.train_abs_error_estimation_weight for output_info in self.outputs_info])


class PlayerNetwork(torch.nn.Module):
    # The player learns the REWARDS
    def __init__(self, 
                 buttons: list, 
                 n_allowed_inputs: int,  
                 extra_linear_features: int,
                 learning_rate: float,
                 activation_function: callable,
                 outputs: List[NamedNetworkOutputs],
                 internal_layer_size: int = 512):
        super().__init__()

        self.n_allowed_inputs = n_allowed_inputs
        self.extra_linear_features = extra_linear_features
        self.learning_rate = learning_rate

        self.activation_function = activation_function

        self.buttons = buttons

        self.dropout = nn.Dropout(p=0.3)

        #self.image_processor = ImageInputProcessor(normalise_channels_across_batch=True, 
        #                                           input_channels=50, 
        #                                           input_width=20, 
        #                                           input_height=18,
        #                                           output_features=512)
        
        # 19k trainable parameters for 18x20x384 input (138k possibilities)
        self.tile_embedding_net = nn.Embedding(num_embeddings=384, embedding_dim=64)  # Image is 18x20, 1 channel which is actually a categorical feature with 384 levels
        self.tile_embedding_norm = nn.LayerNorm([64, 18, 20])

        #self.batch_norm_1 = nn.BatchNorm2d(64)
        # 62k trainable parameters for 64x18x20 input, outputting 64x18x20
        self.conv_1 = Convolution(input_channels=64, output_channels=128, kernel_size=3, activation_function=self.activation_function)
        # 1x1 projection so the tile embedding (64 channels) can be the residual path around conv_1 (128 channels)
        self.conv_1_skip = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=1)
        self.conv_1_norm = nn.LayerNorm([128, 18, 20])
        self.max_pool_1 = nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))  # Shrinks it to 128x9x10 while preserving more info than max pooling (We aren't dealing with sparse activations like in typical image tasks)
        # self.max_pool_1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # Shrinks it to 50x9x10

        #self.batch_norm_2 = nn.BatchNorm2d(128)
        self.conv_2 = Convolution(input_channels=128, output_channels=128, kernel_size=3, activation_function=self.activation_function)  # 128x9x10
        self.conv_2_norm = nn.LayerNorm([128, 9, 10])
        self.max_pool_2 = nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2)) # Shrinks it to 128x4x5

        self.conv_3 = Convolution(input_channels=128, output_channels=128, kernel_size=3, activation_function=self.activation_function)
        self.conv_3_norm = nn.LayerNorm([128, 4, 5])
        self.max_pool_3 = nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))  # Shrinks it to 128x2x2 = 512 features, ready for linear input

        self.flatten = nn.Flatten(start_dim=1)

        # About 250k parameters in each 512 x 512 linear layer
        self.internal_linear_layer_1 = nn.Sequential(
            nn.Linear(512 + extra_linear_features + n_allowed_inputs, internal_layer_size),  # Inputs is the channels x size of the final convolution, + 1 for the current score being fed in as a float, +1 for the previous button pressed being fed in (as the lstm will want to know!)
            nn.Dropout(p=0.3),
            nn.ReLU()
        )
        self.internal_linear_layer_1_norm = nn.LayerNorm(internal_layer_size)
        self.internal_linear_layer_2 = nn.Sequential(
            nn.Linear(internal_layer_size, internal_layer_size),
            nn.Dropout(p=0.3),
            nn.ReLU()
        )
        self.internal_linear_layer_2_norm = nn.LayerNorm(internal_layer_size)
        self.internal_linear_layer_3 = nn.Sequential(
            nn.Linear(internal_layer_size, internal_layer_size),
            nn.Dropout(p=0.3),
            nn.ReLU()
        )
        self.internal_linear_layer_3_norm = nn.LayerNorm(internal_layer_size)

        # 2m parameters in LSTM layer
        self.internal_lstm_layer = nn.LSTM(input_size=internal_layer_size, hidden_size=internal_layer_size, dropout=0.2, batch_first=True, num_layers=1)
        self.internal_lstm_layer_norm = nn.LayerNorm(internal_layer_size)


        self.outputs_info = outputs
        # 16k parameters in all output layers combined
        self.outputs_layers = nn.ModuleList([nn.Linear(internal_layer_size, len(buttons)) for _ in outputs])
        # 16k parameters in all absolute error estimation layers combined
        self.outputs_abs_error_estimation_layers = nn.ModuleList([nn.Linear(internal_layer_size, len(buttons)) for _ in outputs])

        #self.norm_1 = nn.LayerNorm([18, 20])
        #self.norm_2 = nn.LayerNorm([9, 10])

        # Decoding for state prediction
        # 2.5m parameters here
        self.decoder_linear_processor_input_norm = nn.LayerNorm(internal_layer_size + n_allowed_inputs)
        self.decoder_linear_processor = nn.Sequential(
            nn.Linear(internal_layer_size + n_allowed_inputs, internal_layer_size),  # The action taken is just an int but we'll one hot it
            nn.Dropout(p=0.3),
            nn.ReLU(),
            nn.LayerNorm(internal_layer_size),
            nn.Linear(internal_layer_size, internal_layer_size),  # Upscale to match the flattened size before the final conv layer
            nn.Dropout(p=0.3),
            nn.ReLU(),
            nn.LayerNorm(internal_layer_size)
        )

        self.decoder_image_exploder_unflattener = nn.Unflatten(dim=1, unflattened_size=(128, 2, 2))  # Reshape to 128 channels of 2x2, matches final conv layer output
        self.exploder_pixel_shuffle = nn.PixelShuffle(upscale_factor=8)
        self.exploder_upsampler = nn.Upsample(size=[18,20], mode='bilinear', align_corners=True)
        self.exploder_conv_input_norm = nn.LayerNorm([68, 18, 20])
        self.exploder_conv = Convolution(input_channels=68, output_channels=64, kernel_size=7, activation_function=self.activation_function)
        self.exploder_conv_norm = nn.LayerNorm([64, 18, 20])
        self.exploder_conv_2 = Convolution(input_channels=64, output_channels=64, kernel_size=7, activation_function=self.activation_function)
        self.exploder_conv_2_norm = nn.LayerNorm([64, 18, 20])
        self.exploder_conv_3 = Convolution(input_channels=64, output_channels=64, kernel_size=7, activation_function=self.activation_function)

        self.optimizer = optim.AdamW(self.parameters(), lr=learning_rate, amsgrad=True)

    @property
    def total_train_weight(self) -> float:
        return sum([output_info.train_weight + output_info.train_abs_error_estimation_weight for output_info in self.outputs_info])

    @property
    def total_outputs_weight(self) -> float:
        return sum([output_info.weight + output_info.abs_error_estimation_weight for output_info in self.outputs_info])

    def internal_processing(self, x, hidden_state: InternalNetworkState) -> tuple[Any, InternalNetworkState]:
        hidden_state = hidden_state.copy()

        x = self.internal_linear_layer_1(x)
        x = self.internal_linear_layer_1_norm(x)

        x = x + self.internal_linear_layer_2(x)
        x = self.internal_linear_layer_2_norm(x)


        lstm_out, (hidden_state.lstm_hidden_state, hidden_state.lstm_cell_state) = self.internal_lstm_layer(x.unsqueeze(1), (hidden_state.lstm_hidden_state, hidden_state.lstm_cell_state))

        x = x + lstm_out.squeeze(1)
        lstm_out = self.internal_lstm_layer_norm(lstm_out)

        x = x + self.internal_linear_layer_3(x)
        x = self.internal_linear_layer_3_norm(x)

        return x, hidden_state
    
    def tile_embedding(self, x) -> torch.Tensor:
        x = self.tile_embedding_net(x).squeeze(1).movedim(3, 1)
        x = self.tile_embedding_norm(x)
        return x

    def encode_image(self, x):

        embedding: torch.Tensor = self.tile_embedding(x)

        # x = self.batch_norm_1(embedding)
        convolution_1 = self.conv_1(embedding)
        # Residual from the embedding, not from x: x is the raw tile-ID grid, and adding it would inject tile
        # numbers (0-383) as if they were magnitudes (issue #1)
        x = self.conv_1_skip(embedding) + self.dropout(convolution_1)
        x = self.conv_1_norm(x)
        # x = self.norm_1(x)
        x = self.max_pool_1(x)

        # x = self.batch_norm_2(x)
        convolution_2 = self.conv_2(x)
        x = x + self.dropout(convolution_2)
        x = self.conv_2_norm(x)
        x = self.max_pool_2(x)
        # x = self.norm_2(x)

        convolution_3 = self.conv_3(x)
        x = x + self.dropout(convolution_3)
        x = self.conv_3_norm(x)
        x = self.max_pool_3(x)

        x = self.flatten(x)
        return x, embedding
    
    def encode_state(self, x) -> torch.Tensor:
        state_image, state_one_dimensional_features = x
        
        encoded_image, embedding = self.encode_image(state_image)
        
        encoded_state = torch.cat([encoded_image, state_one_dimensional_features], 1)

        return encoded_state, (embedding, encoded_image)
    
    def predict_next_state(self, internal_state, button_press_embedding):
        x = torch.cat((internal_state.deep_internal_state, button_press_embedding), 1)
        x = self.decoder_linear_processor_input_norm(x)

        x = self.decoder_linear_processor(x)
        x = self.decoder_image_exploder_unflattener(x)  # Reshape to 128 channels of 2x2, matches final conv layer output
        x2 = self.decoder_image_exploder_unflattener(internal_state.initial_encoding)  # Reshape to 128 channels of 2x2, matches final conv layer output
        x3 = internal_state.initial_embedding  # Is 64 channels of 18x20
        x = torch.cat((x, x2), dim=1)  # Now we have 256 channels of 2x2
        x = self.exploder_pixel_shuffle(x)  # Upscale by 8x to get 4 channels of 16x16
        x = self.exploder_upsampler(x)  # Upsample to 18x20 with 4 channels

        x = torch.cat((x, x3), dim=1)  # Now have 68 channels of 18x20

        x = self.exploder_conv_input_norm(x)
        x = self.exploder_conv(x)  # Now have 64 channels of 18x20!
        x = self.dropout(x)
        x = self.exploder_conv_norm(x)
        x = self.exploder_conv_2(x)  # Now have 64 channels of 18x20!
        x = self.dropout(x)
        x = self.exploder_conv_2_norm(x)
        x = self.exploder_conv_3(x)  # Now have 64 channels of 18x20!

        return x

    def forward(self, state: NetworkState) -> tuple[NetworkOutputs, IntermediateResults, InternalNetworkState]:
        x = state.state
        hidden_state = state.internal_network_state

        shallow_internal_state, (initial_embedding, initial_encoding) = self.encode_state(x)
        deep_internal_state, hidden_state = self.internal_processing(shallow_internal_state, hidden_state)

        outputs_list = []
        outputs_abs_error_estimation_list = []
        for i, output_info in enumerate(self.outputs_info):
            output_layer = self.outputs_layers[i]
            output = output_layer(deep_internal_state)
            outputs_list.append(output)
            output_abs_error_estimation = self.outputs_abs_error_estimation_layers[i](deep_internal_state)
            outputs_abs_error_estimation_list.append(output_abs_error_estimation)

        total_score_prediction = sum([output * output_info.weight + output_abs_error_estimation * output_info.abs_error_estimation_weight for output, output_info, output_abs_error_estimation in zip(outputs_list, self.outputs_info, outputs_abs_error_estimation_list)]) / self.total_outputs_weight

        intermediate_results = IntermediateResults(initial_embedding, initial_encoding, shallow_internal_state, deep_internal_state)

        outputs = NetworkOutputs(total_score_prediction, 
                                 outputs_list,
                                 outputs_abs_error_estimation_list,
                                 outputs_info=self.outputs_info)

        return outputs, intermediate_results, hidden_state

    def copy(self) -> "PlayerNetwork":
        new_network = PlayerNetwork(buttons=self.buttons, 
                                    extra_linear_features=self.extra_linear_features,
                                    n_allowed_inputs=self.n_allowed_inputs, 
                                    learning_rate=self.learning_rate, 
                                    activation_function=self.activation_function,
                                    outputs=self.outputs_info,
                                    internal_layer_size=self.internal_linear_layer_1[0].out_features)
        new_network.load_state_dict(self.state_dict())
        return new_network
