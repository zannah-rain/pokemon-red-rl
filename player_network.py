import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from self_attention import SelfAttention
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
class NetworkOutputs:
    total_score_prediction: torch.Tensor
    button_press_embedding: torch.Tensor
    result_uncertainty: torch.Tensor
    button_press_embedding_abs_error: torch.Tensor

class NamedNetworkOutputs:
    name: str
    weight: float


class PlayerNetwork(torch.nn.Module):
    # The player learns the REWARDS
    def __init__(self, 
                 buttons: list, 
                 n_allowed_inputs: int,  
                 extra_linear_features: int,
                 learning_rate: float,
                 activation_function: callable,
                 outputs: List[NamedNetworkOutputs]):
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
        
        self.tile_embedding_net = nn.Embedding(num_embeddings=384, embedding_dim=50)  # Image is 18x20, 1 channel which is actually a categorical feature with 384 levels

        #self.batch_norm_1 = nn.BatchNorm2d(50)
        self.conv_1 = Convolution(input_channels=50, output_channels=50, kernel_size=5, activation_function=self.activation_function)
        self.max_pool_1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # Shrinks it to 50x9x10

        #self.batch_norm_2 = nn.BatchNorm2d(50)
        self.conv_2 = Convolution(input_channels=50, output_channels=50, kernel_size=5, activation_function=self.activation_function)  # 50x9x10

        self.flatten = nn.Flatten(start_dim=1)

        self.internal_linear_layer_1 = nn.Sequential(
            nn.Linear(50*9*10 + extra_linear_features + n_allowed_inputs, 512),  # Inputs is the channels x size of the final convolution, + 1 for the current score being fed in as a float, +1 for the previous button pressed being fed in (as the lstm will want to know!)
            nn.Dropout(p=0.3),
            nn.ReLU()
        )
        self.internal_linear_layer_2 = nn.Sequential(
            nn.Linear(512,512),
            nn.Dropout(p=0.3),
            nn.ReLU()
        )
        self.internal_linear_layer_3 = nn.Sequential(
            nn.Linear(512,512),
            nn.Dropout(p=0.3),
            nn.ReLU()
        )
        self.internal_lstm_layer = nn.LSTM(input_size=512, hidden_size=512, dropout=0.2, batch_first=True, num_layers=3)
        self.internal_attention_layer_1 = SelfAttention(embedding_dim=512)

        self.outputs_info = outputs
        self.outputs_layers = [nn.Linear(512, len(buttons)) for _ in outputs]

        self.norm_1 = nn.LayerNorm([18, 20])
        self.norm_2 = nn.LayerNorm([9, 10])

        # Decoding for state prediction
        self.decoder_linear_processor = nn.Sequential(
            nn.Linear(512 + n_allowed_inputs, 512),  # The action taken is just an int but we'll one hot it
            nn.Dropout(p=0.3),
            nn.ReLU(),
            nn.Linear(512,50*9*10),
            nn.Dropout(p=0.3),
            nn.ReLU()
        )

        # Decoder for alternative exploration objective
        self.decoder_image_exploder_alt = nn.Sequential(
            nn.Unflatten(dim=1, unflattened_size=(50, 9, 10)),
            #nn.BatchNorm2d(50),
            nn.Conv2d(in_channels=50, out_channels=50 * (2*2), kernel_size=(5, 5), padding=2),  # Create enough channels to populate wider image
            nn.PixelShuffle(upscale_factor=2),  # Move channels so there's less channels but 2x wider image!
            nn.ReLU(),
            #nn.BatchNorm2d(50),
            nn.Conv2d(in_channels=50, out_channels=50, kernel_size=(5, 5), padding=2),
            nn.ReLU(),
            # nn.Unflatten(dim=0, unflattened_size=[16, 20]),
            nn.Upsample(size=[18, 20], mode="bilinear", align_corners=True)
        )

        self.optimizer = optim.AdamW(self.parameters(), lr=learning_rate, amsgrad=True)

    def internal_processing(self, x, hidden_state: InternalNetworkState) -> tuple[Any, InternalNetworkState]:
        hidden_state = hidden_state.copy()

        x = self.internal_linear_layer_1(x)

        x = x + self.internal_linear_layer_2(x)

        x = x + self.internal_attention_layer_1(x)

        lstm_out, (hidden_state.lstm_hidden_state, hidden_state.lstm_cell_state) = self.internal_lstm_layer(x.unsqueeze(1), (hidden_state.lstm_hidden_state, hidden_state.lstm_cell_state))

        x = x + lstm_out.squeeze(1)

        x = x + self.internal_linear_layer_3(x)

        return x, hidden_state
    
    def tile_embedding(self, x) -> torch.Tensor:
        return self.tile_embedding_net(x).squeeze(1).movedim(3, 1)

    def encode_image(self, x):

        embedding: torch.Tensor = self.tile_embedding(x)

        # x = self.batch_norm_1(embedding)
        convolution_1 = self.conv_1(embedding)
        x = x + self.dropout(convolution_1)  # Linking too! Woo!
        x = self.norm_1(x)
        x = self.max_pool_1(x)

        # x = self.batch_norm_2(x)
        convolution_2 = self.conv_2(x)
        x = x + self.dropout(convolution_2)
        x = self.norm_2(x)

        x = self.flatten(x)
        return x, embedding
    
    def encode_state(self, x) -> torch.Tensor:
        state_image, state_one_dimensional_features = x
        
        encoded_image, embedding = self.encode_image(state_image)
        
        encoded_state = torch.cat([encoded_image, state_one_dimensional_features], 1)

        return encoded_state, (embedding, encoded_image)
    
    def predict_next_state(self, internal_state, button_press_embedding):
        x = torch.cat((internal_state, button_press_embedding), 1)
        x = self.decoder_linear_processor(x)
        x = self.decoder_image_exploder_alt(x)
        return x

    def forward(self, state: NetworkState) -> tuple[NetworkOutputs, IntermediateResults, InternalNetworkState]:
        x = state.state
        hidden_state = state.internal_network_state

        shallow_internal_state, (initial_embedding, initial_encoding) = self.encode_state(x)
        deep_internal_state, hidden_state = self.internal_processing(shallow_internal_state, hidden_state)

        button_press_embedding = self.button_output(deep_internal_state)
        button_press_embedding_abs_error = self.button_output_abs_error_estimation(deep_internal_state)
        result_uncertainty = self.outcome_uncertainty(deep_internal_state)

        final_score_prediction = button_press_embedding + result_uncertainty

        intermediate_results = IntermediateResults(initial_embedding, initial_encoding, shallow_internal_state, deep_internal_state)

        outputs = NetworkOutputs(final_score_prediction, 
                                 button_press_embedding, 
                                 result_uncertainty, 
                                 button_press_embedding_abs_error=button_press_embedding_abs_error)

        return outputs, intermediate_results, hidden_state

    def copy(self) -> "PlayerNetwork":
        new_network = PlayerNetwork(buttons=self.buttons, 
                                    extra_linear_features=self.extra_linear_features,
                                    n_allowed_inputs=self.n_allowed_inputs, 
                                    learning_rate=self.learning_rate, 
                                    activation_function=self.activation_function)
        new_network.load_state_dict(self.state_dict())
        return new_network
