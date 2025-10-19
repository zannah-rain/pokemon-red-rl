from player_network import PlayerNetwork, NetworkState, InternalNetworkState
from replay_memory import ReplayMemory, Transition
from pathlib import Path
import torch
import torch.nn.functional as F
from collections import deque
import torch.nn as nn


class Player:

    def __init__(self, 
                 player_network: PlayerNetwork,
                 network_checkpoint_path: Path,
                 optimizer,
                 optimizer_checkpoint_path: Path,
                 memory: ReplayMemory,
                 memory_checkpoint_path: Path,
                 device,
                 n_allowed_inputs: int,
                 gamma: float = 0.99,
                 uncertainty_gamma: float = 0.9) -> None:

        self.player_network: PlayerNetwork = player_network
        self.target_network: PlayerNetwork = player_network.copy()

        self.network_checkpoint_path = network_checkpoint_path

        # TODO: Don't we need a separate optimizer for player_target??
        self.optimizer = optimizer
        self.optimizer_checkpoint_path = optimizer_checkpoint_path

        # Track responses to normalise action selection
        self.Q_estimates = None
        self.Q_history = deque(maxlen=1_000)
        self.Q_history_sd = deque(maxlen=1_000)

        self.memory = memory
        self.memory_checkpoint_path = memory_checkpoint_path

        self.device = device
        self.n_allowed_inputs = n_allowed_inputs

        self.gamma = gamma
        self.uncertainty_gamma = uncertainty_gamma


    @staticmethod
    def create_player(buttons, 
                      n_allowed_inputs,
                      activation_function,
                      learning_rate,
                      network_checkpoint_path,
                      optimizer_checkpoint_path,
                      memory_checkpoint_path,
                      memory_size: int,
                      device,
                      gamma: float,
                      uncertainty_gamma: float) -> "Player":
        player = PlayerNetwork(
                  buttons=buttons, 
                  n_allowed_inputs=n_allowed_inputs,
                  activation_function=activation_function,
                  learning_rate=learning_rate).to(device)
        
        return Player(player_network=player,
                      network_checkpoint_path=network_checkpoint_path,
                      optimizer_checkpoint_path=optimizer_checkpoint_path,
                      memory_checkpoint_path=memory_checkpoint_path,
                      device=device,
                      n_allowed_inputs=n_allowed_inputs,
                      optimizer=player.optimizer,
                      memory=ReplayMemory(memory_size, checkpoint_path=memory_checkpoint_path),
                      gamma=gamma,
                      uncertainty_gamma=uncertainty_gamma)
    
    def load_checkpoint(self) -> None:
        if self.checkpoint_path.exists():
            self.player_network.load_state_dict(torch.load(self.checkpoint_path))
        if self.optimizer_checkpoint_path.exists():
            self.optimizer.load_state_dict(torch.load(self.optimizer_checkpoint_path))
        if self.memory_checkpoint_path.exists():
            self.memory = torch.load(self.memory_checkpoint_path)

    def save_checkpoint(self) -> None:
        torch.save(self.player_network.state_dict(keep_vars=True), self.network_checkpoint_path)
        torch.save(self.optimizer.state_dict(), self.optimizer_checkpoint_path)

    def select_action(self, state: NetworkState, temperature: float):# -> Any | Tensor:
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.

            network_outputs, intermediate_results, internal_network_state = self.player_network(state)
            score_estimates = network_outputs.button_press_embedding
            uncertainty_estimates = network_outputs.result_uncertainty
            self.Q_estimates = network_outputs.total_score_prediction

            self.Q_history_sd.append(self.Q_estimates.var())
            if len(self.Q_history_sd) > 1:
                Q_normalised = self.Q_estimates * (sum(self.Q_history_sd) / len(self.Q_history_sd)) / self.Q_estimates.var()
                Q_normalised = Q_normalised - Q_normalised.min()
                Q_temp = F.gumbel_softmax(Q_normalised, tau=temperature, hard=True)
            else:
                Q_temp = F.gumbel_softmax(self.Q_estimates, tau=temperature, hard=True)
            chosen_option = Q_temp.argmax(dim=1).view(1, 1)

            best_move_picked = (chosen_option == self.Q_estimates.max(1)[1].view(1, 1))
            return chosen_option, intermediate_results, internal_network_state, best_move_picked

    def combined_loss(self, min_batch_size: int, gamma: float, uncertainty_gamma: float) -> torch.Tensor:
        if len(self.memory) < min_batch_size:
            return None, None

        transitions = self.memory.sample(min_batch_size)
        # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
        # detailed explanation). This converts batch-array of Transitions
        # to Transition of batch-arrays.
        batch = Transition(*zip(*transitions))

        # Compute a mask of non-final states and concatenate the batch elements
        # (a final state would've been the one after which simulation ended)
        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                            batch.next_state)), device=self.device, dtype=torch.bool)
        state_batch_image = torch.cat([i[0] for i in batch.state])
        state_batch_linear = torch.cat([i[1] for i in batch.state])
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)
        next_state_batch_image = torch.cat([i[0] for i in batch.next_state])
        next_state_batch_linear = torch.cat([i[1] for i in batch.next_state])
        lstm_hidden_state_batch = torch.cat(batch.lstm_initial_hidden_state, dim=1)
        lstm_cell_state_batch = torch.cat(batch.lstm_initial_cell_state, dim=1)

        if reward_batch.std() != 0:
            reward_batch = (reward_batch - reward_batch.mean()) / reward_batch.std()
        else:
            reward_batch = reward_batch - reward_batch.mean()

        # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
        # columns of actions taken. These are the actions which would've been taken
        # for each batch state according to policy_net
        network_state: NetworkState = NetworkState(state=(state_batch_image, state_batch_linear), internal_network_state=InternalNetworkState(lstm_hidden_state=lstm_hidden_state_batch, lstm_cell_state=lstm_cell_state_batch))

        player_network_outputs, player_network_intermediate_results, player_network_internal_network_state = self.player_network(network_state)
        button_press_embedding_raw = player_network_outputs.button_press_embedding
        button_score_raw = player_network_outputs.total_score_prediction
        button_uncertainty_raw = player_network_outputs.result_uncertainty
        lstm_hidden_state_batch_out = player_network_internal_network_state.lstm_hidden_state
        
        button_press_embedding = button_score_raw.gather(1, action_batch)
        button_uncertainty = button_uncertainty_raw.gather(1, action_batch)

        state_prediction_button_press = F.one_hot(action_batch, num_classes=self.n_allowed_inputs).squeeze(1)
        # Add gradient to button press according to new selection scheme
        expected_next_state_given_this_button_with_grad_through_button = self.player_network.predict_next_state(internal_state=player_network_intermediate_results.deep_internal_state.detach(), button_press_embedding=state_prediction_button_press - F.gumbel_softmax(button_press_embedding_raw, tau=1).detach() + F.gumbel_softmax(button_press_embedding_raw, tau=1))
        expected_next_state_given_this_button_no_button_grad = self.player_network.predict_next_state(internal_state=player_network_intermediate_results.deep_internal_state, button_press_embedding=state_prediction_button_press)

        next_embedded_states = self.player_network.tile_embedding(next_state_batch_image).detach()

        # Compute Huber loss
        understanding_criterion = nn.SmoothL1Loss(reduction="mean")
        understanding_loss = understanding_criterion(expected_next_state_given_this_button_no_button_grad, next_embedded_states)

        # Per-record loss to help steer score loss function towards pressing trickier buttons!
        understanding_rowwise_criterion = nn.SmoothL1Loss(reduction="none")
        understanding_rowwise_loss = understanding_rowwise_criterion(expected_next_state_given_this_button_with_grad_through_button, next_embedded_states).mean(dim=[1, 2, 3])  # One overall mean
        understanding_rowwise_loss = (understanding_rowwise_loss - understanding_rowwise_loss.mean()) / understanding_rowwise_loss.std()

        # Compute V(s_{t+1}) for all next states.
        # Expected values of actions for non_final_next_states are computed based
        # on the "older" target_net; selecting their best reward with max(1)[0].
        # This is merged based on the mask, such that we'll have either the expected
        # state value or 0 in case the state was final.
        next_state_values = torch.zeros(min_batch_size, device=self.device)
        next_uncertainty_values = torch.zeros(min_batch_size, device=self.device)
        next_button_press_uncertainty = torch.zeros(min_batch_size, device=self.device)
        with torch.no_grad():

            next_network_state: NetworkState = NetworkState(state=(next_state_batch_image, next_state_batch_linear), internal_network_state=player_network_internal_network_state)
            next_network_outputs, intermediate_results, next_internal_state = self.target_network(next_network_state)
            next_button_press_total = next_network_outputs.button_press_embedding
            next_button_press_scores = next_network_outputs.total_score_prediction
            next_button_press_uncertainty = next_network_outputs.result_uncertainty
            next_lstm_hidden_state = next_internal_state.lstm_hidden_state
            # Calculate variety!
            # (Doesn't matter which dim, it's square!) TODO?
            # Computes the quantile of proximity between all the internal states in this batch
            # For batch size 200, computes distance to the second closest other row
            # batch_uniqueness_raw = torch.quantile(torch.cdist(intermediate_results[0].detach(), intermediate_results[0].detach()), 0.02, dim=0)
            batch_variety_raw = torch.cdist(intermediate_results.initial_encoding.detach(), intermediate_results.initial_encoding.detach()).mean(dim=1)
            batch_shallow_variety_raw = torch.cdist(intermediate_results.initial_embedding.detach(), intermediate_results.initial_embedding.detach()).mean(dim=[1, 2, 3])
            batch_variety = (batch_variety_raw - batch_variety_raw.mean()) / batch_variety_raw.std()  # Very naive normalisation to get it roughly to the same scale as the other exploratory objective
            batch_shallow_variety = (batch_shallow_variety_raw - batch_shallow_variety_raw.mean()) / batch_shallow_variety_raw.std()
            # batch_uniqueness = (batch_uniqueness_raw - batch_uniqueness_raw.mean()) / batch_uniqueness_raw.std()

            # Calculate impact!
            # Computes the quantile of proximity between all the original & next internal states in this batch
            #batch_impact_raw = torch.quantile(torch.cdist(next_internal_state.detach(), next_internal_state.detach()), 0.01, dim=0)
            #batch_impact = (batch_impact_raw - batch_variety_raw.mean()) / batch_variety_raw.std()  # Very naive normalisation to get it roughly to the same scale as the other exploratory objective
            
            next_state_values[non_final_mask] = next_button_press_scores.max(1)[0]
            next_uncertainty_values[non_final_mask] = next_button_press_uncertainty.max(1)[0]
            # next_button_press_uncertainty[non_final_mask] = next_button_press_uncertainty.max(1)[0]  # TODO should use the button selected from line above rather than max uncertainty!


        # Compute the expected Q values
        expected_state_action_values = ((next_state_values + (batch_variety + batch_shallow_variety) / 3) * gamma) + reward_batch.squeeze()  # The scale of this is probably way off, should probably be less than 1 to not mess up prediction training
        expected_uncertainty_action_values = (next_uncertainty_values * uncertainty_gamma) + understanding_rowwise_loss.detach()

        # Compute Huber loss
        score_criterion = nn.SmoothL1Loss(reduction="mean")
        score_loss = score_criterion(button_press_embedding, expected_state_action_values.unsqueeze(1))
        uncertainty_loss = score_criterion(button_uncertainty, expected_uncertainty_action_values.unsqueeze(1))

        return score_loss, uncertainty_loss, understanding_loss, batch_variety_raw.mean(), batch_shallow_variety_raw.mean()

    def train(self, min_batch_size: int):
        if len(self.memory) < min_batch_size:
            return None, None, None, None, None
        
        score_loss, uncertainty_loss, outcome_prediction_loss, variety, shallow_variety = self.combined_loss(min_batch_size=min_batch_size, gamma=0.99, uncertainty_gamma=0.9)

        # Rescale to avoid the outcome being super skewed by the outcome optimizer just because it has more outputs
        #if outcome_prediction_loss.sum() > score_loss.sum() / 4:
        #    outcome_prediction_loss /= (outcome_prediction_loss.sum() / (score_loss.sum() / 4))
        
        # Reset gradients in both models
        self.optimizer.zero_grad()

        # Score higher if outcome prediction was worse, IE: to maximise score, we want to take actions we don't know the outcomes of
        # Weird that this just cancels out with the score summing???? WRONG! Even score should want outcome prediction to get better, just the choice of outcome to be not ideal!
        # score_loss = score_loss - (outcome_prediction_loss * 0.5)

        #score_loss.backward(retain_graph=True)
        #for param_that_shouldnt_get_grad in [player.decoder_linear_processor, player.decoder_image_exploder_alt]:
        #    for subnet in param_that_shouldnt_get_grad.parameters():
        #        subnet.grad *= 0
        (outcome_prediction_loss + uncertainty_loss + score_loss).backward()

        # total_loss = score_loss + outcome_prediction_loss  # TODO issue: score loss gradients may encourage outcome predictor to get worse if score is underpredicted! grads from that shouldn't go there!

        # Accumulate both losses
        # total_loss.backward()

        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.player_network.parameters(), 100)
        # torch.nn.utils.clip_grad_value_(outcome_learner.parameters(recurse=False), 100)

        self.optimizer.step()

        return float(score_loss), float(uncertainty_loss), float(outcome_prediction_loss), float(variety), float(shallow_variety)

    def update_target_network(self, tau: float):
        target_net_state_dict = self.target_network.state_dict()
        policy_net_state_dict = self.player_network.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*tau + target_net_state_dict[key]*(1-tau)  # TODO alternative objectives don't need this?
        self.target_network.load_state_dict(target_net_state_dict)
