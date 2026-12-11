import sys
import os
import numpy as np

from exploration import ExplorationTracker


# Accodring to interwebs
max_hp = 703  # Max hp in game
max_attack = 366
max_def = 458
max_spec = 406
max_speed = 378
max_iv = 15
max_ev = 510
max_level = 100
experience_level_50 = 200_000
max_ev = 65535

# When scoring pokemon:
# The current stats basically preclude any IV/EV specific rating
# So max stat should also be accounted for
# Score = current score + max score


class ScoreTracker:

    def __init__(self,
                 current_player_money: float = 0,
                 current_badges: float = 0,
                 exploration: ExplorationTracker = None):
        self.current_player_money = current_player_money
        self.current_badges = current_badges
        # Unique tiles and maps visited (#29, #30): saved and reloaded with the checkpoints by pokered.run
        self.exploration = exploration if exploration is not None else ExplorationTracker()

    def money_delta(self, player_data) -> float:
        new_money = player_data.money
        delta = new_money - self.current_player_money
        self.current_player_money = new_money
        return delta
    
    def badges_delta(self, player_data) -> float:
        new_badges = player_data.num_badges
        delta = new_badges - self.current_badges
        self.current_badges = new_badges
        return delta

    def calculate_score(self, player_data, wrapper, game) -> float:
        self.exploration.visit_from_game(game)
        money_delta = self.money_delta(player_data)
        badges_delta = self.badges_delta(player_data)
        pokemon_in_party = player_data.num_pokemon_in_party
        pokedex = wrapper.get_pokedex()
        player_party_reward = 0
        if player_data.num_pokemon_in_party > 0:
            for i in range(player_data.num_pokemon_in_party):
                try:
                    sys.stdout = open(os.devnull, "w")
                    this_pokemon = wrapper.get_pokemon_from_party(i+1)

                    # Rewards for base stats
                    stat_score = (
                        this_pokemon.max_hp / max_hp +
                        this_pokemon.attack / max_attack +  # bulbasaur has 300 base total stats!
                        this_pokemon.defense / max_def +
                        this_pokemon.special / max_spec +
                        this_pokemon.speed / max_speed
                    ) / 5

                    #iv_score = ( IV's are always represented in stats
                    #    this_pokemon.attack_defense_iv / max_iv +
                    #    this_pokemon.speed_special_iv / max_iv
                    #) / 2

                    # player_party_reward += 1 / (10 * this_pokemon.catch_rate)
                    # player_party_reward += this_pokemon.pokedex_num / 300

                    # Rewards for current state
                    battle_status_score = (
                        this_pokemon.current_hp / this_pokemon.max_hp +  # Max hp
                        (this_pokemon.status == 0) +
                        int(this_pokemon.pp_move_1 != 0) +
                        int(this_pokemon.pp_move_2 != 0) +
                        int(this_pokemon.pp_move_3 != 0) +
                        int(this_pokemon.pp_move_4 != 0)
                    ) / 6
                    
                    training_score = (
                        this_pokemon.level / max_level +
                        this_pokemon.experience / (experience_level_50 * 2) +
                    
                        #this_pokemon.attack_ev / max_ev + EVs are accounted for in stats
                        #this_pokemon.special_ev / max_ev +
                        #this_pokemon.defense_ev / max_ev +
                        #this_pokemon.hp_ev / max_ev +
                        #this_pokemon.speed_ev / max_ev +

                        int(this_pokemon.move_1 != 0) +
                        int(this_pokemon.move_2 != 0) +
                        int(this_pokemon.move_3 != 0) +
                        int(this_pokemon.move_4 != 0)
                    ) / 6

                    player_party_reward += stat_score * 1000 + battle_status_score / 100 + training_score * 1000

                    sys.stdout = sys.__stdout__
                except ValueError:
                    pass  # Maybe the data is not initially available

        reward = (
            #money_delta / 100_000 + # More money = better?
            player_data.num_badges * 30 + # Definitely badges are good
            # pokemon_in_party + # Full party better (now covered by player party reward)
            pokedex.get_number_pokemon_caught() + 
            pokedex.get_number_pokemon_seen() +
            player_party_reward +
            self.exploration.score  # +1 per new tile, +10 per new map: reward is the score change, so each first visit pays once
            # recent_outcome_learner_loss / 2  # The worse the understanding of the outcome, the better! (weird!) NOW HANDLED DIRECTLY IN LEARNER!
        )

        return reward

