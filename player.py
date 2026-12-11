from typing import List

from player_network import NamedNetworkOutputs, PlayerNetwork, NetworkState, InternalNetworkState, NetworkOutputs
from replay_memory import ReplayMemory, Transition
from pathlib import Path
import torch
import torch.nn.functional as F
from collections import deque
import torch.nn as nn
from tqdm import tqdm
import time
import json


def _to_device(value, device):
    """Move tensors to device, recursing into (named) tuples such as Transition and state_data."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        moved = [_to_device(v, device) for v in value]
        return type(value)(*moved) if hasattr(value, "_fields") else tuple(moved)
    return value


def action_probabilities(q: torch.Tensor, temperature: float) -> torch.Tensor:
    """Softmax over standardised action values.

    Each row of q is standardised across actions ((q - mean) / std), so the result doesn't depend on the scale or
    offset of the values (including their sign), then divided by the temperature. Higher temperature means more
    random; as the temperature approaches 0 this approaches always picking the best action. If all values in a row
    are equal, the result is uniform.
    """
    z = (q - q.mean(dim=1, keepdim=True)) / (q.std(dim=1, keepdim=True, unbiased=False) + 1e-6)
    return F.softmax(z / temperature, dim=1)


def sample_action(q: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sample one action per row from action_probabilities (a single sampling step). Returns shape [rows, 1]."""
    return torch.multinomial(action_probabilities(q, temperature), 1)


def scale_reward(reward: torch.Tensor) -> torch.Tensor:
    """Fixed, sign-preserving compression of the score change: sign(r) * log(1 + |r|) (issue #9).

    Replaces per-batch standardisation, which turned zero rewards negative, inflated rare spikes and gave the same
    transition a different target depending on the rest of its batch. 0 -> 0, +1 -> 0.69, +10 -> 2.4, +370 -> 5.9.
    """
    return torch.sign(reward) * torch.log1p(reward.abs())


def abs_error_target(error: torch.Tensor, next_error: torch.Tensor, gamma: float, future_active: bool) -> torch.Tensor:
    """Target for an uncertainty (abs error) head (issue #8).

    Scaled like the Q targets, (1 - gamma) * e + gamma * e', so a constant per-step error e settles at e rather than
    e / (1 - gamma) (~100x at gamma 0.99). Before future rewards are switched on, the target is just e, matching the
    Q targets.
    """
    if not future_active:
        return error
    return (1 - gamma) * error + gamma * next_error


class Player:

    def __init__(self, 
                 player_network: PlayerNetwork,
                 network_checkpoint_path: Path,
                 optimizer,
                 optimizer_checkpoint_path: Path,
                 memory: ReplayMemory,
                 memory_checkpoint_path: Path,
                 target_checkpoint_path: Path,
                 device,
                 n_allowed_inputs: int,
                 json_info_path: Path,
                 gamma: float = 0.99,
                 uncertainty_gamma: float = 0.99,
                 gamma_activation_samples: int = 50 * 1024) -> None:

        self.player_network: PlayerNetwork = player_network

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

        self.target_network: PlayerNetwork = player_network.copy().to(device)  # copy() builds the network on the CPU
        # The target network only provides training targets, so it always runs in eval mode (no dropout or
        # random RReLU slopes); otherwise every bootstrap target, novelty distance and prediction target is noisy.
        self.target_network.eval()
        self.target_checkpoint_path = target_checkpoint_path

        self.device = device
        self.n_allowed_inputs = n_allowed_inputs

        self.gamma = gamma
        self.uncertainty_gamma = uncertainty_gamma

        self.epoch = 0  # Training steps taken
        self.samples_trained = 0  # Transitions trained on, summed over training steps
        self.gamma_activation_samples = gamma_activation_samples  # Future rewards are used once this many samples have been trained

        self.json_info_path = json_info_path


    @staticmethod
    def create_player(buttons, 
                      n_allowed_inputs,
                      extra_linear_features,
                      activation_function,
                      learning_rate,
                      network_checkpoint_path,
                      optimizer_checkpoint_path,
                      memory_checkpoint_path,
                      target_checkpoint_path,
                      memory_size: int,
                      device,
                      gamma: float,
                      uncertainty_gamma: float,
                      player_net_internal_layer_size: int,
                      outputs: List[NamedNetworkOutputs],
                      json_info_path: Path,
                      gamma_activation_samples: int) -> "Player":
        player = PlayerNetwork(
                  buttons=buttons, 
                  n_allowed_inputs=n_allowed_inputs,
                  extra_linear_features=extra_linear_features,
                  activation_function=activation_function,
                  learning_rate=learning_rate,
                  internal_layer_size=player_net_internal_layer_size,
                  outputs=outputs).to(device)
        
        return Player(player_network=player,
                      network_checkpoint_path=network_checkpoint_path,
                      optimizer_checkpoint_path=optimizer_checkpoint_path,
                      memory_checkpoint_path=memory_checkpoint_path,
                      target_checkpoint_path=target_checkpoint_path,
                      device=device,
                      n_allowed_inputs=n_allowed_inputs,
                      optimizer=player.optimizer,
                      memory=ReplayMemory(memory_size, checkpoint_path=memory_checkpoint_path),
                      gamma=gamma,
                      uncertainty_gamma=uncertainty_gamma,
                      gamma_activation_samples=gamma_activation_samples,
                      json_info_path=json_info_path)

    def load_checkpoint(self) -> None:
        if self.network_checkpoint_path.exists():
            self.player_network.load_state_dict(torch.load(self.network_checkpoint_path, map_location=self.device))
            if not self.target_checkpoint_path.exists():
                self.target_network.load_state_dict(torch.load(self.network_checkpoint_path, map_location=self.device))
        if self.optimizer_checkpoint_path.exists():
            self.optimizer.load_state_dict(torch.load(self.optimizer_checkpoint_path, map_location=self.device))
        if self.memory_checkpoint_path.exists():
            self.memory.load_checkpoint()
        if self.target_checkpoint_path.exists():
            self.target_network.load_state_dict(torch.load(self.target_checkpoint_path, map_location=self.device))
        if self.json_info_path.exists():
            with open(self.json_info_path, "r") as f:
                info = json.load(f)
                self.player_network.epoch = info["epoch"]
                self.epoch = info["epoch"]
                # Older checkpoints counted training steps of 1,024 samples ("gamma_activation_epoch")
                self.samples_trained = info.get("samples_trained", info["epoch"] * 1024)
                if "gamma_activation_samples" in info:
                    self.gamma_activation_samples = info["gamma_activation_samples"]
                elif "gamma_activation_epoch" in info:
                    self.gamma_activation_samples = info["gamma_activation_epoch"] * 1024
        self.target_network.eval()

    def save_checkpoint(self) -> None:
        torch.save(self.player_network.state_dict(keep_vars=True), self.network_checkpoint_path)
        torch.save(self.target_network.state_dict(keep_vars=True), self.target_checkpoint_path)
        torch.save(self.optimizer.state_dict(), self.optimizer_checkpoint_path)
        with open(self.json_info_path, "w") as f:
            json.dump({
                "epoch": self.epoch,
                "samples_trained": self.samples_trained,
                "gamma_activation_samples": self.gamma_activation_samples
            }, f)

    def select_action(self, state: NetworkState, temperature: float, pick_best: bool = False):# -> Any | Tensor:
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.

            self.player_network.eval()
            network_outputs, intermediate_results, internal_network_state = self.player_network(state)
            self.player_network.train()

            self.Q_estimates = network_outputs.total_score_prediction

            self.Q_history_sd.append(self.Q_estimates.var())
            #if len(self.Q_history_sd) > 1:
            #    Q_normalised = self.Q_estimates * (sum(self.Q_history_sd) / len(self.Q_history_sd)) / self.Q_estimates.var()
            #    Q_normalised = Q_normalised - Q_normalised.min()
            #    Q_temp = F.gumbel_softmax(Q_normalised, tau=temperature, hard=True)
            #else:
            chosen_option = sample_action(self.Q_estimates, temperature)

            best_move_picked = (chosen_option == self.Q_estimates.max(1)[1].view(1, 1))

            if pick_best:
                chosen_option = self.Q_estimates.max(1)[1].view(1, 1)
                best_move_picked = torch.tensor([[True]], device=self.device)

            return chosen_option, intermediate_results, internal_network_state, best_move_picked, network_outputs

    def combined_loss(self, batch_size: int):
        print("Sampling from replay memory...")

        # Replay memory is kept on the CPU; move the sampled transitions to the training device once (issue #11)
        transitions = [_to_device(t, self.device) for t in self.memory.sample(batch_size)]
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


        start_time = time.time()
        print("Doing forward pass to recompute target network lstm states across batch...")

        # Chain the target network's LSTM state through the sampled transitions (in observed order, though not
        # necessarily contiguous), giving its internal state at each transition's current and next state.
        # (The player network's per-transition pass that used to run here was never used: issue #6.)
        target_network_hidden_state_batch = torch.zeros_like(lstm_hidden_state_batch)
        target_network_cell_state_batch = torch.zeros_like(lstm_cell_state_batch)
        current_state_target_network_hidden_state_batch = torch.zeros_like(lstm_hidden_state_batch)
        current_state_target_network_cell_state_batch = torch.zeros_like(lstm_cell_state_batch)
        for i, this_transition in enumerate(transitions):
            if i == 0:
                initial_internal_state = InternalNetworkState(lstm_hidden_state=this_transition.lstm_initial_hidden_state, lstm_cell_state=this_transition.lstm_initial_cell_state)

                with torch.no_grad():
                    _, _, target_network_internal_state_for_grad = self.target_network(NetworkState(state=this_transition.state, internal_network_state=initial_internal_state))

                    # Target net at current state also starts from the initial state stored in memory TODO: Actually store this from the main run, the start of the batch having this artificial closeness to player net / shock of starting from same state might be harmful
                    current_state_target_network_hidden_state_batch[:, i, :] = this_transition.lstm_initial_hidden_state
                    current_state_target_network_cell_state_batch[:, i, :] = this_transition.lstm_initial_cell_state

                    # Target net state at next state starts from the result of running the target net from the current state's initial internal state (As it's one step after)
                    target_network_hidden_state_batch[:, i, :] = target_network_internal_state_for_grad.lstm_hidden_state
                    target_network_cell_state_batch[:, i, :] = target_network_internal_state_for_grad.lstm_cell_state

                    # Run target network on both this and next state simultaneously to get correct internal state for both
                    combined_network_state = NetworkState(state=(torch.cat([this_transition.state[0], this_transition.next_state[0]]), 
                                                                 torch.cat([this_transition.state[1], this_transition.next_state[1]])), 
                                                          internal_network_state=InternalNetworkState(lstm_hidden_state=torch.cat([initial_internal_state.lstm_hidden_state, target_network_internal_state_for_grad.lstm_hidden_state], dim=1), 
                                                                                                      lstm_cell_state=torch.cat([initial_internal_state.lstm_cell_state, target_network_internal_state_for_grad.lstm_cell_state], dim=1)))
                    _, _, target_network_internal_state_for_grad = self.target_network(combined_network_state)
            else:
                with torch.no_grad():
                    # Target net at current state is also the result of running the target net forward from the previous state's internal state
                    current_state_target_network_hidden_state_batch[:, i, :] = target_network_internal_state_for_grad.lstm_hidden_state[:, 0, :]
                    current_state_target_network_cell_state_batch[:, i, :] = target_network_internal_state_for_grad.lstm_cell_state[:, 0, :]

                    # Target net at next state is the result of running the target net forward from the previous state's internal state
                    target_network_hidden_state_batch[:, i, :] = target_network_internal_state_for_grad.lstm_hidden_state[:, 1, :]
                    target_network_cell_state_batch[:, i, :] = target_network_internal_state_for_grad.lstm_cell_state[:, 1, :]

                    combined_network_state = NetworkState(state=(torch.cat([this_transition.state[0], this_transition.next_state[0]]), 
                                                                 torch.cat([this_transition.state[1], this_transition.next_state[1]])), 
                                                          internal_network_state=InternalNetworkState(lstm_hidden_state=torch.cat([current_state_target_network_hidden_state_batch[:, i, :].unsqueeze(1), target_network_internal_state_for_grad.lstm_hidden_state[:, 1, :].unsqueeze(1)], dim=1), 
                                                                                                      lstm_cell_state=torch.cat([current_state_target_network_cell_state_batch[:, i, :].unsqueeze(1), target_network_internal_state_for_grad.lstm_cell_state[:, 1, :].unsqueeze(1)], dim=1)))
                    _, _, target_network_internal_state_for_grad = self.target_network(combined_network_state)

        end_time = time.time()
        print(f"Time taken for forward pass to recompute target network lstm states: {end_time - start_time:.4f} seconds")

        print("Rescaling rewards...")

        reward_batch = scale_reward(reward_batch)  # Fixed scale, independent of the rest of the batch (#9)

        print("Re-running network forward pass for batch... (Might be mostly done already above?)")
        start_time = time.time()

        # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
        # columns of actions taken. These are the actions which would've been taken
        # for each batch state according to policy_net
        network_state: NetworkState = NetworkState(state=(state_batch_image, state_batch_linear), internal_network_state=InternalNetworkState(lstm_hidden_state=lstm_hidden_state_batch, lstm_cell_state=lstm_cell_state_batch))
        target_network_state: NetworkState = NetworkState(state=(state_batch_image, state_batch_linear), internal_network_state=InternalNetworkState(lstm_hidden_state=current_state_target_network_hidden_state_batch, lstm_cell_state=current_state_target_network_cell_state_batch))

        player_network_outputs, player_network_intermediate_results, player_network_internal_network_state = self.player_network(network_state)
        target_network_outputs, _, _ = self.target_network(target_network_state)

        end_time = time.time()
        print(f"Time taken for forward pass: {end_time - start_time:.4f} seconds")

        print("Gathering outputs for taken actions...")

        gathered_outputs = []
        gathered_outputs_abs_error_estimations = []
        gathered_outputs_target_net = []
        for i, output_info in enumerate(self.player_network.outputs_info):
            output = player_network_outputs.outputs_list[i]
            gathered_output = output.gather(1, action_batch)
            gathered_outputs.append(gathered_output)

            output_abs_error_estimation = player_network_outputs.outputs_abs_error_estimation_list[i]
            gathered_output_abs_error_estimation = output_abs_error_estimation.gather(1, action_batch)
            gathered_outputs_abs_error_estimations.append(gathered_output_abs_error_estimation)

            target_output = target_network_outputs.outputs_list[i].detach()
            gathered_target_output = target_output.gather(1, action_batch)
            gathered_outputs_target_net.append(gathered_target_output)

        state_prediction_button_press = F.one_hot(action_batch, num_classes=self.n_allowed_inputs).squeeze(1)

        print("Computing expected next state predictions and understanding loss...")
        # Add gradient to button press according to new selection scheme
        # TODO: Should first part of this really be detached? I think so but not sure. Want to encourange picking that button without actually becoming worse at prediction
        expected_next_state_given_this_button_no_button_grad = self.player_network.predict_next_state(internal_state=player_network_intermediate_results, button_press_embedding=state_prediction_button_press.detach())

        next_embedded_states = self.target_network.tile_embedding(next_state_batch_image).detach()
        # next_embedded_states_delta = next_embedded_states - player_network_intermediate_results.initial_embedding.detach()
        # Each output value should have mean 0 and sd 1 across the batch
        # next_embedded_states = next_embedded_states - next_embedded_states.mean(dim=0, keepdim=True) / (next_embedded_states.std(dim=0, keepdim=True) + 1e-6)

        # TODO: Try to scale each objective loss according to difficulty. If screen isn't really changing much, predicting it is easy, so loss will be low, so net won't care about it much

        # Compute Huber loss
        understanding_criterion = nn.SmoothL1Loss(reduction="sum")
        understanding_loss = understanding_criterion(expected_next_state_given_this_button_no_button_grad, next_embedded_states) / batch_size

        # Per-record loss to help steer score loss function towards pressing trickier buttons!
        understanding_rowwise_criterion = nn.SmoothL1Loss(reduction="none")
        understanding_rowwise_loss = understanding_rowwise_criterion(expected_next_state_given_this_button_no_button_grad, next_embedded_states).abs().amax(dim=[1, 2, 3]).detach()
        # Scale according to delta size too, to avoid bias against small changes in screen state (which are still important to predict well)
        # understanding_rowwise_loss /= (next_embedded_states_delta.std(dim=[1, 2, 3] + 1e-6)

        print("Computing expected next state values...")

        # Compute V(s_{t+1}) for all next states.
        # Expected values of actions for non_final_next_states are computed based
        # on the "older" target_net; selecting their best reward with max(1)[0].
        # This is merged based on the mask, such that we'll have either the expected
        # state value or 0 in case the state was final.
        output_next_state_values = []
        output_next_state_values_abs_error_estimations = []
        for i, output_info in enumerate(self.player_network.outputs_info):
            output_next_state_values.append(torch.zeros(batch_size, device=self.device))
            output_next_state_values_abs_error_estimations.append(torch.zeros(batch_size, device=self.device))
        with torch.no_grad():
            # TODO: Dont we need gradients to flow back through player_network_internal_network_state here? 
            next_network_state: NetworkState = NetworkState(state=(next_state_batch_image, next_state_batch_linear), internal_network_state=InternalNetworkState(lstm_hidden_state=target_network_hidden_state_batch, lstm_cell_state=target_network_cell_state_batch))
            next_network_outputs, intermediate_results, next_internal_state = self.target_network(next_network_state)
            
            # Calculate variety!
            # (Doesn't matter which dim, it's square!) TODO?
            # Computes the quantile of proximity between all the internal states in this batch
            # For batch size 200, computes distance to the second closest other row
            #batch_uniqueness_raw = torch.quantile(torch.cdist(intermediate_results.initial_embedding.detach().flatten(1), intermediate_results.initial_embedding.detach().flatten(1)), 0.02, dim=1)
            #batch_uniqueness_raw = (batch_uniqueness_raw - batch_uniqueness_raw.mean()) / (batch_uniqueness_raw.std() + 1e-6)

            #batch_variety_raw = torch.cdist(intermediate_results.initial_encoding.detach(), intermediate_results.initial_encoding.detach()).mean(dim=1)
            #batch_variety_raw = (batch_variety_raw - batch_variety_raw.mean()) / (batch_variety_raw.std() + 1e-6)

            #batch_shallow_variety_raw = torch.cdist(intermediate_results.initial_embedding.detach().flatten(1), intermediate_results.initial_embedding.detach().flatten(1)).mean(dim=1)
            #batch_shallow_variety_raw = (batch_shallow_variety_raw - batch_shallow_variety_raw.mean()) / (batch_shallow_variety_raw.std() + 1e-6)

            # Newstyle distances rely on the given sample of transitions being in observed order
            ordered_shallow_min_distances = torch.cdist(intermediate_results.initial_encoding.detach(), intermediate_results.initial_encoding.detach(), p=1).cummin(dim=1)[0].diag(diagonal=-1)
            ordered_deep_min_distances = torch.cdist(intermediate_results.initial_embedding.detach().flatten(1), intermediate_results.initial_embedding.detach().flatten(1), p=1).cummin(dim=1)[0].diag(diagonal=-1)
            ordered_shallow_min_distances = (ordered_shallow_min_distances - ordered_shallow_min_distances.mean()) / (ordered_shallow_min_distances.std() + 1e-6)  # TODO consider if normalizing is beneficial
            ordered_deep_min_distances = (ordered_deep_min_distances - ordered_deep_min_distances.mean()) / (ordered_deep_min_distances.std() + 1e-6)
            ordered_shallow_min_distances = torch.cat((torch.zeros(1, device=self.device), ordered_shallow_min_distances))
            ordered_deep_min_distances = torch.cat((torch.zeros(1, device=self.device), ordered_deep_min_distances))

            # The total of these is now normalised to mean 0 and sd 1 across the batch
            # batch_variety = (batch_variety_raw - batch_variety_raw.mean()) / batch_variety_raw.std()  # Very naive normalisation to get it roughly to the same scale as the other exploratory objective
            # batch_shallow_variety = (batch_shallow_variety_raw - batch_shallow_variety_raw.mean()) / batch_shallow_variety_raw.std()
            # batch_uniqueness = (batch_uniqueness_raw - batch_uniqueness_raw.mean()) / batch_uniqueness_raw.std()

            # Calculate impact!
            # Computes the quantile of proximity between all the original & next internal states in this batch
            #batch_impact_raw = torch.quantile(torch.cdist(next_internal_state.detach(), next_internal_state.detach()), 0.01, dim=0)
            #batch_impact = (batch_impact_raw - batch_variety_raw.mean()) / batch_variety_raw.std()  # Very naive normalisation to get it roughly to the same scale as the other exploratory objective
            
            # Indeed! These need to be taken from a consistent output, not mixed between buttons. Otherwise we can get stuck in a loop easily:
            # Say we have one option with by far the best overall score, but a different option has the best uncertainty
            # Then we will get stuck picking the option with the best overall score, and not gathering data to improve the uncertainty estimate of the other option
            next_total_score = next_network_outputs.total_score_prediction

            # TODO: Could try taking the sum here instead of the maximum? Maybe just for the error estimations. We want to get into situations that have a lot of options with high uncertainty rather than get stuck exploring one outlier for a whole batch
            # However due to move selection this would diverge the two networks, so we'd need a separate output in the player net to estimate this, which is then ignored in the target net
            # TODO: Should these actually use the max total score, or the max for each?
            # I think using the max for each is correct, as we want to estimate the value of the state assuming best possible future action selection
            # However action selection policy is not very stable. We don't want to ignore areas with high uncertainty just because the current policy doesn't pick them often, we want to save that info in case we decide to explore it later
            # The downside to this is, what if different objectives are pointing in different directions? Then the net will pick one mostly randomly, once it's then closer to that objective it will increase further as the gamma factor kicks in and commit to going in that direction for a while
            # This seems ideal actually? As long as each non-score objective is set up to eventually decay to 0 once fully explored, the net will eventually return to exploring other areas once one area is fully explored
            # Otherwise using the total, each sub objective is just learning what it's expected value is under the current action selection policy, which is not what we want, we want to learn the best action selection policy for each sub objective, then pick the best overall option
            next_gathered_outputs = []
            next_gathered_outputs_abs_error_estimations = []
            for i, output_info in enumerate(self.player_network.outputs_info):
                output = next_network_outputs.outputs_list[i]
                # gathered_output = output.gather(1, next_total_score.max(1)[1].view(-1, 1))
                # next_gathered_outputs.append(gathered_output)
                gathered_output = output.gather(1, output.max(1)[1].view(-1, 1))
                next_gathered_outputs.append(gathered_output)

                output_abs_error_estimation = next_network_outputs.outputs_abs_error_estimation_list[i]
                # gathered_output_abs_error_estimation = output_abs_error_estimation.gather(1, next_total_score.max(1)[1].view(-1, 1))
                gathered_output_abs_error_estimation = output_abs_error_estimation.gather(1, output_abs_error_estimation.max(1)[1].view(-1, 1))
                next_gathered_outputs_abs_error_estimations.append(gathered_output_abs_error_estimation)

            # TODO: I think all heuristics must be defined that they eventually decay to 0 compared to prioritising score...
            # Error estimation works fine for this already
            # Maybe other heuristics should be defined as the non-absolute error or something
            # Otherwise, the net can always get stuck in some sort of local minima, maximising a heuristic in an area it's very good at doing that in and never exploring other areas / eventually prioritising score

            for i, output_info in enumerate(self.player_network.outputs_info):
                output_next_state_values[i][non_final_mask] = next_gathered_outputs[i][non_final_mask].squeeze()
                output_next_state_values_abs_error_estimations[i][non_final_mask] = next_gathered_outputs_abs_error_estimations[i][non_final_mask].squeeze()

        print("Computing losses...")

        # TODO: How are the gradients moderated against how likely the net is to make the same action again to actually get to the next state?

        # Compute expected Q values for each first order output
        outputs_q_values = list()

        # No point including future rewards until target net isn't complete garbage
        # Multiplying by 1 - gamma makes the scale of the rewards invariant to gamma (undoing the sum of the infinite geometric series)
        future_active = self.samples_trained >= self.gamma_activation_samples
        if not future_active:
            # Disable future rewards for initial training period to stabilise learning
            print(f"Gamma not yet activated ({self.samples_trained} / {self.gamma_activation_samples} samples trained)")
            outputs_q_values.append(reward_batch)  # Slight boost to reward to compensate for lack of future rewards
            outputs_q_values.append(ordered_shallow_min_distances.unsqueeze(1))
            outputs_q_values.append(ordered_deep_min_distances.unsqueeze(1))
            outputs_q_values.append(understanding_rowwise_loss.unsqueeze(1))
        else:
            for i in range(len(self.player_network.outputs_info)):
                outputs_q_values.append(output_next_state_values[i].unsqueeze(1) * self.gamma)
            
            #outputs_q_values[0] += batch_variety_raw.unsqueeze(1)
            #outputs_q_values[1] += batch_shallow_variety_raw.unsqueeze(1)
            #outputs_q_values[2] += batch_uniqueness_raw.unsqueeze(1)
            outputs_q_values[0] += reward_batch * (1 - self.gamma)
            outputs_q_values[1] += ordered_shallow_min_distances.unsqueeze(1) * (1 - self.gamma)
            outputs_q_values[2] += ordered_deep_min_distances.unsqueeze(1) * (1 - self.gamma)
            outputs_q_values[3] += understanding_rowwise_loss.unsqueeze(1) * (1 - self.gamma)

        # Compute Huber loss for first order outputs
        score_criterion = nn.SmoothL1Loss(reduction="sum")
        outputs_losses = list()
        for i in range(len(self.player_network.outputs_info)):
            outputs_losses.append(score_criterion(gathered_outputs[i], outputs_q_values[i]) / batch_size)

        # Compute expected Q values for the abs error estimation output
        outputs_abs_error_q_values = list()
        for i in range(len(self.player_network.outputs_info)):
            error = (gathered_outputs_target_net[i] - outputs_q_values[i]).abs().detach().squeeze(1)
            outputs_abs_error_q_values.append(abs_error_target(error, output_next_state_values_abs_error_estimations[i].detach(),
                                                               self.uncertainty_gamma, future_active))

        # Compute Huber loss for estimating the abs error of first order outputs
        outputs_abs_error_losses = list()
        for i in range(len(self.player_network.outputs_info)):
            outputs_abs_error_losses.append(score_criterion(gathered_outputs_abs_error_estimations[i], outputs_abs_error_q_values[i].unsqueeze(1)) / batch_size)

        # Compute understanding loss

        # Normalise total wanted outputs to avoid general target inflation over time (usually due to gamma effects)
        # Each component is normalised to mean 0 and sd 1 across the batch TODO
        # I think normalising these is actually a mistake despite general target inflation, as it means any great increase in average reward immediately makes all previous estimates wrong, the net tries to re-learn everything at once rather than just the new good stuff
        # Also bear in mind average inflation will also hit the predictions for the next state values too, cancelling out some of the effect
        # expected_state_action_values = (expected_state_action_values - expected_state_action_values.mean()) / (expected_state_action_values.std() + 1e-6)  # TODO check normalised across right dim (don't want to normalise each output to have same total value)
        # expected_uncertainty_action_values = (expected_uncertainty_action_values - expected_uncertainty_action_values.mean()) / (expected_uncertainty_action_values.std() + 1e-6)

        return outputs_losses, outputs_abs_error_losses, understanding_loss, ordered_shallow_min_distances.mean(), ordered_deep_min_distances.mean()

    def train(self, batch_size: int):
        if len(self.memory) < batch_size:
            return None, None, None, None, None

        self.epoch += 1
        self.samples_trained += batch_size

        print("Training player network...")
        first_order_losses, error_estimation_losses, understanding_loss, ordered_shallow_min_distances, ordered_deep_min_distances = self.combined_loss(batch_size=batch_size)
        print("Gradients calculated...")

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

        #original_score_loss = score_loss.item()
        #original_score_abs_error_estimation_loss = score_abs_error_estimation_loss.item()
        #original_uncertainty_loss = uncertainty_loss.item()
        #original_outcome_prediction_loss = outcome_prediction_loss.item()

        # Very rough scaling
        #smallest_loss = min(score_loss.item(), uncertainty_loss.item(), outcome_prediction_loss.item(), score_abs_error_estimation_loss.item())
        #if smallest_loss == 0:
        #    smallest_loss = 1.0
        
        #score_loss = score_loss * (smallest_loss / score_loss.item())
        #uncertainty_loss = uncertainty_loss * (smallest_loss / uncertainty_loss.item())
        #outcome_prediction_loss = outcome_prediction_loss * (smallest_loss / outcome_prediction_loss.item())
        #score_abs_error_estimation_loss = score_abs_error_estimation_loss * (smallest_loss / score_abs_error_estimation_loss.item())

        # Each separate backwards call takes 12 sec, or one overall one also takes 12 sec! I know which one I prefer!!!
        #start_time = time.time()
        #print("Backpropagating first order losses...")
        #for i, loss in tqdm(enumerate(first_order_losses)):
        #    (loss * self.player_network.outputs_info[i].train_weight / self.player_network.total_train_weight).backward(retain_graph=True)
        #print("Backpropagating error estimation losses...")
        #for i, loss in tqdm(enumerate(error_estimation_losses)):
        #    (loss * self.player_network.outputs_info[i].train_abs_error_estimation_weight / self.player_network.total_train_weight).backward(retain_graph=True)
        #print("Backpropagating state prediction loss...")
        #(understanding_loss / self.player_network.total_train_weight).backward(retain_graph=True)
        #end_time = time.time()
        #print(f"Time taken for backpropagation (Repeated backwards calls): {end_time - start_time:.4f} seconds")

        # Testing time taken for adding all losses together and backpropagating at once
        start_time = time.time()
        total_loss = understanding_loss / self.player_network.total_train_weight
        for i, loss in tqdm(enumerate(first_order_losses)):
            total_loss += (loss * self.player_network.outputs_info[i].train_weight / self.player_network.total_train_weight)
        for i, loss in tqdm(enumerate(error_estimation_losses)):
            total_loss += (loss * self.player_network.outputs_info[i].train_abs_error_estimation_weight / self.player_network.total_train_weight)
        total_loss.backward()
        end_time = time.time()
        print(f"Time taken for backpropagation (One backwards call): {end_time - start_time:.4f} seconds")

        # total_loss = score_loss + outcome_prediction_loss  # TODO issue: score loss gradients may encourage outcome predictor to get worse if score is underpredicted! grads from that shouldn't go there!

        # Accumulate both losses
        # total_loss.backward()

        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.player_network.parameters(), 100)
        # torch.nn.utils.clip_grad_value_(outcome_learner.parameters(recurse=False), 100)
        print("Running optimizer step...")
        self.optimizer.step()

        return first_order_losses, error_estimation_losses, understanding_loss, float(ordered_shallow_min_distances), float(ordered_deep_min_distances)

    def update_target_network(self, tau: float):
        target_net_state_dict = self.target_network.state_dict()
        policy_net_state_dict = self.player_network.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*tau + target_net_state_dict[key]*(1-tau)  # TODO alternative objectives don't need this?
        self.target_network.load_state_dict(target_net_state_dict)
        self.target_network.eval()
