# TODO
# Input current score & previous action? so the exploration routine can figure out what wins using live logic as well as training
# Use transformers!
# Predict score & outcomepredloss separately! So the training of each don't interfere with each other!
# Can also predict how unknown EVERY possible button press would be, and use that somehow?
# Weight training samples by time proximity to error (maybe decay abs error backwards at the same rate as gamma?)
# Also prediction of outcome loss doesn't need Qifying, it's just about the next frame!
# Don't just reward novelty, predict it separately (like separate prediction of score and surprise)! So reasoning can be applied better
# Novelty metric from further through the network as a measure of "out of comfort zone" / "self growth"
# Novelty of button press
# Find a way to reward NOVELTY on top of VARIETY
# consider novelty as mean distance rather than quantile, might better find unusual situations?
# Predict error of predicted state along with each button separately (and any other component of score!)
# Selectively forget memories to align standard deviation of reward towards 1?
# Predicting each score component individually would enable adaptive behaviour changes, as the subcomponents are well behaved (m0s1 assumption)
# TODO: Classify unsupervised learning: Is new state real or randomized (shuffled). Predict for predicted state, press buttons with more random predicted state.
# TODO: Subgoals for learning

import os

# Load CUDA kernels on first use instead of all at start-up (issue #43). PyTorch sets this itself, but only when it
# initialises CUDA, and torch.cuda.is_available() (in resolve_device) initialises the CUDA runtime earlier. Without
# this, every GPU process commits ~6.8 GB of system memory instead of ~1.7 GB.
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")

import pyboy
import pyboy.botsupport
import pyboy.plugins.game_wrapper_pokemon_gen1
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import random
import sys
import os
from dataclasses import dataclass
from typing import Callable, Optional
# TODO: Decode past the encoding stage, as just removing info in the encoder will be improving the decoding loss!

from player import Player
from player_network import InternalNetworkState, NetworkState, NamedNetworkOutputs
from calculate_score import ScoreTracker
from exploration import ExplorationTracker

from collections import namedtuple, deque
from pathlib import Path

state_data = namedtuple("state_data", ["screen_data", "state_linear_features"])

DEFAULT_ROM_PATH = Path("roms/Pokemon - Red Version (USA, Europe) (SGB Enhanced).gb")

# Training schedule (issue #4): small batches often. Training costs ~30 ms per sample whatever the batch size, so
# this gives ~66x more updates than the old 1,024-every-1,024 schedule for a replay ratio of 4.
BATCH_SIZE = 64  # Transitions per training step
TRAIN_EVERY = 16  # Decisions between training steps
LEARNING_STARTS = 1024  # Stored transitions needed before training starts
GAMMA_ACTIVATION_SAMPLES = 50 * 1024  # Samples trained before future rewards are used (the old 50 updates x 1,024); see issue #35
CHECKPOINT_EVERY = 5 * 1024  # Decisions between checkpoint saves
PLOT_EVERY = 1024  # Decisions between training-stats records / live plot redraws
# The play-time LSTM state blend (issue #5) divides by a batch size; pinned to the old value so the smaller training
# batch doesn't make that blending ~16x stronger. Remove when #5 is fixed.
LSTM_STATE_BLEND_BATCH_SIZE = 1024
GAMMA = 0.99
UNCERTAINTY_GAMMA = 0.99
EPS_START = 1
EPS_END = 0.1  # Temperature decays from EPS_START towards this over ~EPS_DECAY decisions
EPS_DECAY = 1_000_000 # 1_000_000
TAU = 0.05
LR = 0.001
PLAYER_NET_INTERNAL_LAYER_SIZE = 512

PLAYER_JSON_INFO_FILENAME = "player_network_info.json"
EXPLORATION_FILENAME = "exploration.json"  # Tiles and maps already visited, so a resumed run isn't paid for them again
PLAYER_CHECKPOINT_FILENAME = "player.pkl"
PLAYER_OPTIMIZER_FILENAME = "player_opt.pkl"
TARGET_CHECKPOINT_FILENAME = "target.pkl"
PYBOY_CHECKPOINT_FILENAME = "game.pkl"
MEMORY_CHECKPOINT_FILENAME = "memory.pkl"

def resolve_device(name: str) -> torch.device:
    """"auto" = CUDA if available, else CPU; otherwise "cpu" or "cuda"."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)



def configure_determinism(device: torch.device) -> None:
    """Make CUDA training as repeatable as PyTorch allows (issue #36). Call before any CUDA work.

    Bilinear nn.Upsample in the decoder has no deterministic CUDA backward, so warn_only=True: PyTorch warns
    once and uses the non-deterministic kernel there. Same-seed GPU runs can therefore still differ slightly.
    CPU runs are already deterministic and are left alone.
    """
    if device.type != "cuda":
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # Must be set before cuBLAS initialises
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

def to_cpu_state(state: "state_data") -> "state_data":
    """Replay memory lives in CPU RAM whatever device the networks use (issue #11)."""
    return state_data(screen_data=state.screen_data.cpu(), state_linear_features=state.state_linear_features.cpu())

allowed_input = namedtuple("allowedinput", ("name", "input", "release"))
allowed_inputs = [
    allowed_input("UP", pyboy.WindowEvent.PRESS_ARROW_UP, pyboy.WindowEvent.RELEASE_ARROW_UP),
    allowed_input("DOWN", pyboy.WindowEvent.PRESS_ARROW_DOWN, pyboy.WindowEvent.RELEASE_ARROW_DOWN),
    allowed_input("RIGHT", pyboy.WindowEvent.PRESS_ARROW_RIGHT, pyboy.WindowEvent.RELEASE_ARROW_RIGHT),
    allowed_input("LEFT", pyboy.WindowEvent.PRESS_ARROW_LEFT, pyboy.WindowEvent.RELEASE_ARROW_LEFT),
    allowed_input("A", pyboy.WindowEvent.PRESS_BUTTON_A, pyboy.WindowEvent.RELEASE_BUTTON_A),
    allowed_input("B", pyboy.WindowEvent.PRESS_BUTTON_B, pyboy.WindowEvent.RELEASE_BUTTON_B),
    allowed_input("SELECT", pyboy.WindowEvent.PRESS_BUTTON_SELECT, pyboy.WindowEvent.RELEASE_BUTTON_SELECT),
    allowed_input("START", pyboy.WindowEvent.PRESS_BUTTON_START, pyboy.WindowEvent.RELEASE_BUTTON_START)
    # allowed_input("PASS", pyboy.WindowEvent.PASS, pyboy.WindowEvent.PASS)
]

POLICIES = ("learn", "frozen", "random")


@dataclass
class RunConfig:
    """Options for a run. The defaults reproduce `python pokered.py`: windowed, real time, with sound,
    resuming from and saving checkpoints in the working directory."""
    rom_path: Path = DEFAULT_ROM_PATH
    window_type: Optional[str] = None  # None = PyBoy's default window; "headless" for benchmarks
    sound: bool = True
    emulation_speed: Optional[int] = None  # None = PyBoy's default (real time); 0 = unlimited
    checkpoint_dir: Path = Path(".")  # Network, optimizer and training-info checkpoints
    memory_path: Path = Path(MEMORY_CHECKPOINT_FILENAME)  # Replay memory checkpoint
    game_state_path: Path = Path(PYBOY_CHECKPOINT_FILENAME)  # Emulator save state checkpoint
    save_checkpoints: bool = True
    max_decisions: Optional[int] = None  # None = run forever
    seed: Optional[int] = None
    policy: str = "learn"  # "learn": play and train; "frozen": play without training; "random": uniform random buttons
    plot: bool = True
    device: str = "auto"  # "auto" (CUDA if available), "cpu" or "cuda". Networks and training run here; replay memory stays on the CPU
    save_cartridge_ram_on_exit: bool = True  # Only relevant when max_decisions ends the run
    on_decision: Optional[Callable[["DecisionInfo"], None]] = None


@dataclass
class DecisionInfo:
    """Passed to RunConfig.on_decision after every decision (once the chosen button has been pressed)."""
    decision: int  # 1-based count of decisions made in this run
    game: pyboy.PyBoy
    wrapper: object
    player_data: object
    score: float
    train_steps: int


@dataclass
class Run:
    steps_done: int
    current_internal_state: InternalNetworkState
    frame_id: int = 0
    best_move_picked: deque = deque(maxlen=300)


def should_train(decisions: int, memory_size: int) -> bool:
    """Whether to run a training step after this many decisions, given the replay memory's size."""
    return decisions % TRAIN_EVERY == 0 and memory_size >= max(LEARNING_STARTS, BATCH_SIZE)


def create_player(config: RunConfig) -> Player:
    device = resolve_device(config.device)
    return Player.create_player(buttons=allowed_inputs,
                                n_allowed_inputs=len(allowed_inputs),
                                extra_linear_features=5,
                                activation_function=nn.RReLU(),
                                learning_rate=LR,
                                network_checkpoint_path=config.checkpoint_dir / PLAYER_CHECKPOINT_FILENAME,
                                optimizer_checkpoint_path=config.checkpoint_dir / PLAYER_OPTIMIZER_FILENAME,
                                memory_checkpoint_path=config.memory_path,
                                target_checkpoint_path=config.checkpoint_dir / TARGET_CHECKPOINT_FILENAME,
                                memory_size=100_000,
                                device=device,
                                gamma=GAMMA,
                                uncertainty_gamma=UNCERTAINTY_GAMMA,
                                player_net_internal_layer_size=PLAYER_NET_INTERNAL_LAYER_SIZE,
                                json_info_path=config.checkpoint_dir / PLAYER_JSON_INFO_FILENAME,
                                gamma_activation_samples=GAMMA_ACTIVATION_SAMPLES,
                                outputs=[
                                    #NamedNetworkOutputs(name="batch_variety", short_name="V", weight=0.05, abs_error_estimation_weight=0.1, train_weight=0.1, train_abs_error_estimation_weight=0.05),
                                    #NamedNetworkOutputs(name="batch_shallow_variety", short_name="SV", weight=0.05, abs_error_estimation_weight=0.1, train_weight=0.1, train_abs_error_estimation_weight=0.05),
                                    #NamedNetworkOutputs(name="batch_uniqueness", short_name="U", weight=0.05, abs_error_estimation_weight=0.1, train_weight=0.1, train_abs_error_estimation_weight=0.05),
                                    NamedNetworkOutputs(name="score", short_name="S", weight=1.0, abs_error_estimation_weight=0.5, train_weight=0.5, train_abs_error_estimation_weight=0.25),
                                    NamedNetworkOutputs(name="ordered_shallow_min_distances", short_name="OSMD", weight=1.0, abs_error_estimation_weight=0.2, train_weight=0.2, train_abs_error_estimation_weight=0.1),
                                    NamedNetworkOutputs(name="ordered_deep_min_distances", short_name="ODMD", weight=1.0, abs_error_estimation_weight=0.2, train_weight=0.2, train_abs_error_estimation_weight=0.1),
                                    NamedNetworkOutputs(name="understanding_error", short_name="UE", weight=1.0, abs_error_estimation_weight=0, train_weight=1.0, train_abs_error_estimation_weight=0.1)])


def run(config: RunConfig = RunConfig()) -> None:
    if config.policy not in POLICIES:
        raise ValueError(f"Unknown policy {config.policy!r}, expected one of {POLICIES}")

    if config.seed is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

    pyboy_kwargs = dict(sound=config.sound, game_wrapper=True)
    if config.window_type is not None:
        pyboy_kwargs["window_type"] = config.window_type
    base_game = pyboy.PyBoy(str(config.rom_path), **pyboy_kwargs)
    if config.emulation_speed is not None:
        base_game.set_emulation_speed(config.emulation_speed)
    wrapper = base_game.game_wrapper()
    bot_interface = base_game.botsupport_manager()

    if config.plot:
        from plot_stats import plot_stats  # Imported here: creating the figure at import time isn't wanted in headless runs

    device = resolve_device(config.device)
    configure_determinism(device)
    player = create_player(config)
    player.load_checkpoint()

    if len(player.memory.memory) > 0:
        run = Run(steps_done=len(player.memory.memory),
                  current_internal_state=InternalNetworkState(lstm_hidden_state=player.memory.memory[-1].lstm_initial_hidden_state.to(device), lstm_cell_state=player.memory.memory[-1].lstm_initial_cell_state.to(device)))
    else:
        run = Run(steps_done=0,
                  current_internal_state=InternalNetworkState(lstm_hidden_state=torch.zeros([1, 1, PLAYER_NET_INTERNAL_LAYER_SIZE], device=device), lstm_cell_state=torch.zeros([1, 1, PLAYER_NET_INTERNAL_LAYER_SIZE], device=device)))

    screen = bot_interface.screen()
    # screen_data = np.moveaxis(screen.screen_ndarray(), [2], [0])
    #compressed_screen_background = bot_interface.tilemap_background()
    #compressed_screen_foreground = bot_interface.tilemap_window()
    #screen_data = np.moveaxis(compressed_screen_background.signed_tile_data)

    screen_data = wrapper.game_area().base
    state = state_data(screen_data=torch.tensor(data=screen_data.astype(np.int16), dtype=torch.int, device=device).unsqueeze(0).unsqueeze(0),
                       state_linear_features=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float, device=device))  # Linear features = prior_reward, prior_action

    queued_key = None
    queue_time = 0

    decisions_since_last_training = 0
    decisions_made = 0
    first_order_losses = None
    error_losses = None
    outcome_learner_loss = 0
    uncertainty_loss = 0
    ordered_shallow_min_distances = 0
    ordered_deep_min_distances = 0

    if os.path.exists(config.game_state_path):
        with open(config.game_state_path, "rb") as f:
            base_game.load_state(f)
        print("Reloaded past state!")

    # One score tracker per run (it holds state: money, badges, tiles and maps visited)
    exploration_path = config.checkpoint_dir / EXPLORATION_FILENAME
    score_tracker = ScoreTracker(exploration=ExplorationTracker.load(exploration_path) if exploration_path.exists() else None)


    action = None
    score = None
    reward = None
    current_intermediate_results = None
    current_shallow_internal_state = None
    temperature = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * 1 / EPS_DECAY)

    training_stats = list()
    live_stats = deque(maxlen=500)


    while config.max_decisions is None or decisions_made < config.max_decisions:
        run.frame_id += 1

        try:
            sys.stdout = open(os.devnull, "w")
            player_data = wrapper.get_player()
            sys.stdout = sys.__stdout__
        except ValueError:
            sys.stdout = sys.__stdout__
            base_game.tick()
            continue

        if queued_key is not None:
            queue_time -= 1
            if queue_time <= 0:
                base_game.send_input(queued_key)
                base_game.tick()
                queued_key = None
                continue

        # Only do one action per 30 frames
        if run.frame_id % 30 != 0:
            base_game.tick()
            continue

        # Get info about current state (after previous action, before next action)
        screen_data = wrapper.game_area().base

        # Handle rewards
        prior_score = score
        score = score_tracker.calculate_score(player_data=player_data, wrapper=wrapper, game=base_game)

        # player(forward) to now return internal state as well!!
        # Calculate current excitement / interest to feed back in!
        # TODO!
        # predicted_state_image = player.predict_next_state(internal_state=current_intermediate_results, button_press_embedding=state_prediction_button_press)

        #next_embedded_states = player.tile_embedding(next_state_batch_image).detach()

        # Compute Huber loss
        #understanding_criterion = nn.SmoothL1Loss(reduction="mean")
        #understanding_loss = understanding_criterion(expected_next_state_given_this_button_no_button_grad, next_embedded_states)

        # Per-record loss to help steer score loss function towards pressing trickier buttons!
        #understanding_rowwise_criterion = nn.SmoothL1Loss(reduction="none")
        #understanding_rowwise_loss = understanding_rowwise_criterion(expected_next_state_given_this_button_with_grad_through_button, next_embedded_states).mean(dim=[1, 2, 3])  # One overall mean


        prior_state = state

        if action is None:
            state_action = torch.tensor([0], device=device)
        else:
            state_action = action
        state = state_data(screen_data=torch.tensor(data=screen_data.astype(np.int16), dtype=torch.int, device=device).unsqueeze(0).unsqueeze(0),
                           state_linear_features=torch.cat(
                                [
                                    #torch.tensor([[reward if reward is not None else 0.0,
                                    #               temperature if temperature is not None else 0.0,
                                    #               deep_variety_buffer[-1] if deep_variety_buffer else 0.0,
                                    #               shallow_variety_buffer[-1] if shallow_variety_buffer else 0.0,
                                    #               uniqueness_buffer[-1] if uniqueness_buffer else 0.0,
                                    #               ]], dtype=torch.float, device=device),
                                    torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float, device=device),
                                    F.one_hot(state_action, num_classes=len(allowed_inputs)).squeeze(1)
                                ], dim=1
                           ))

        if (prior_score is not None and score is not None):
            reward = score - prior_score
            # reward = score  # Maybe lstm can handle this better
            if action is not None:
                player.memory.push(to_cpu_state(prior_state), action.cpu(), to_cpu_state(state), torch.tensor([[reward]], dtype=torch.float),
                                   run.current_internal_state.lstm_hidden_state.cpu(), run.current_internal_state.lstm_cell_state.cpu())

        # Make decision on next action
        temperature = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * run.steps_done / EPS_DECAY)
        run.steps_done += 1

        if config.policy == "random":
            action = torch.randint(0, len(allowed_inputs), (1, 1), device=device)
        else:
            current_network_state = NetworkState(state=state, internal_network_state=run.current_internal_state)

            action, current_intermediate_results, current_internal_network_state, this_best_move_picked, network_outputs = player.select_action(current_network_state, temperature, pick_best=False)
            mem_change = (run.current_internal_state.lstm_cell_state.detach() - current_internal_network_state.lstm_cell_state.detach()).abs().mean().item()

            # Only update changes to internal state proportionally to the average time between transitions sampled from memory
            average_time_between_memory_samples = max(1, len(player.memory.memory) / LSTM_STATE_BLEND_BATCH_SIZE)
            run.current_internal_state = InternalNetworkState(lstm_hidden_state=current_internal_network_state.lstm_hidden_state.detach() / average_time_between_memory_samples + run.current_internal_state.lstm_hidden_state.detach() * (1 - 1 / average_time_between_memory_samples),
                                                               lstm_cell_state=current_internal_network_state.lstm_cell_state.detach() / average_time_between_memory_samples + run.current_internal_state.lstm_cell_state.detach() * (1 - 1 / average_time_between_memory_samples))
            run.best_move_picked.append(this_best_move_picked)

        if (decisions_since_last_training > LEARNING_STARTS) and (decisions_since_last_training % 25 == 0):
            # TODO: Do not compare this record against itself
            # This is very slooooow
            # intermediate_results_buffer.append(current_intermediate_results)
            # deep_variety_buffer.append(torch.cdist(intermediate_results_buffer[-1].initial_encoding.detach(), torch.cat([i.initial_encoding for i in intermediate_results_buffer]).detach()).mean(dim=[0, 1]))
            # shallow_variety_buffer.append(torch.cdist(intermediate_results_buffer[-1].initial_embedding.detach().flatten(1), torch.cat([i.initial_embedding.flatten(1) for i in intermediate_results_buffer]).detach()).mean(dim=[0, 1]))
            # uniqueness_buffer.append(torch.quantile(torch.cdist(intermediate_results_buffer[-1].initial_embedding.detach().flatten(1), torch.cat([i.initial_embedding.flatten(1) for i in intermediate_results_buffer]).detach()), 0.02, dim=1))
            # live_stats.append({"decision_id": decisions_since_last_training, "basic_variety": shallow_variety_buffer[-1], "fulfilling_variety": deep_variety_buffer[-1], "uniqueness": uniqueness_buffer[-1]})
            pass

        button_to_press = allowed_inputs[action]
        if config.policy == "random":
            print(f"{button_to_press[0]}")
        else:
            print(f"{button_to_press[0]}\tT: {network_outputs.total_score_prediction.squeeze()[action].item():.1f}\tMemChg: {mem_change:.2f}\t" + "\t".join([f"{output_info.short_name}: {network_output.squeeze()[action].item():.3f}\t{output_info.short_name+'(E):'} {error_output.squeeze()[action].item():.1f}" for i, (output_info, network_output, error_output) in enumerate(zip(player.player_network.outputs_info, network_outputs.outputs_list, network_outputs.outputs_abs_error_estimation_list))]))

        base_game.send_input(button_to_press[1])
        base_game.tick()

        queued_key = button_to_press[2]
        queue_time = 5

        decisions_made += 1
        if config.on_decision is not None:
            config.on_decision(DecisionInfo(decision=decisions_made, game=base_game, wrapper=wrapper, player_data=player_data,
                                            score=score, train_steps=player.epoch))

        decisions_since_last_training += 1
        if config.save_checkpoints and (decisions_since_last_training % CHECKPOINT_EVERY) == 0:
            print("Saving checkpoint...")
            with open(config.game_state_path, "wb") as f:
                base_game.save_state(f)
            player.save_checkpoint()
            score_tracker.exploration.save(exploration_path)
            torch.save(player.memory.memory, config.memory_path)

        if config.policy == "learn" and decisions_since_last_training % PLOT_EVERY == 0:
            training_stats.append({"batch_id": run.frame_id/(30*PLOT_EVERY),
                                   "score": score,
                                   "score_loss": first_order_losses[0].item() if first_order_losses is not None else 0.0,
                                   "score_error_loss": error_losses[0].item() if first_order_losses is not None else 0.0,
                                   "state_prediction_loss": understanding_loss.item() if first_order_losses is not None else 0.0,
                                   "state_prediction_error_loss": first_order_losses[3].item() if first_order_losses is not None else 0.0,
                                   "ordered_shallow_min_distances_actual": ordered_shallow_min_distances,
                                   "ordered_shallow_min_distances_loss": first_order_losses[1].item() if first_order_losses is not None else 0.0,
                                   "ordered_shallow_min_distances_error_loss": error_losses[1].item() if first_order_losses is not None else 0.0,
                                   "ordered_deep_min_distances_actual": ordered_deep_min_distances,
                                   "ordered_deep_min_distances_loss": first_order_losses[2].item() if first_order_losses is not None else 0.0,
                                   "ordered_deep_min_distances_error_loss": error_losses[2].item() if first_order_losses is not None else 0.0,
                                   "temperature": temperature})

        if config.policy == "learn" and should_train(decisions_since_last_training, len(player.memory)):
            print("Training on batch...")
            first_order_losses, error_losses, understanding_loss, ordered_shallow_min_distances, ordered_deep_min_distances = player.train(batch_size=BATCH_SIZE)
            #if first_order_losses is not None:
            #    print(f"Losses: Variety: {first_order_losses[0].item():.4f} (Err: {error_losses[0].item():.4f})\n Shallow Variety: {first_order_losses[1].item():.4f} (Err: {error_losses[1].item():.4f})\n Uniqueness: {first_order_losses[2].item():.4f} (Err: {error_losses[2].item():.4f})\n Score: {first_order_losses[3].item():.4f} (Err: {error_losses[3].item():.4f})\n Ordered Shallow Min Distances: {first_order_losses[4].item():.4f} (Err: {error_losses[4].item():.4f})\n Ordered Deep Min Distances: {first_order_losses[5].item():.4f} (Err: {error_losses[5].item():.4f})\n State Prediction: {first_order_losses[6].item():.4f} (Err: {error_losses[6].item():.4f})")

            player.update_target_network(tau=TAU)

            if first_order_losses is None:
                continue

            if config.plot and decisions_since_last_training % PLOT_EVERY == 0:
                plot_stats(training_stats=training_stats, best_move_picked=run.best_move_picked, live_stats = live_stats)

            # Invalidate current state after training, otherwise the bulk of learning is done because of adjustments to the score from a learning loop!
            # I don't think this is needed any more as the reward has been decoupled from the current state of the network
            #prior_score = None
            #prior_state = None
            #state = None
            #action = None
            #reward = None

    base_game.stop(save=config.save_cartridge_ram_on_exit)


if __name__ == "__main__":
    run(RunConfig())
