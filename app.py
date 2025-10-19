import pygame
import pygame.sprite

import json
from pathlib import Path
import time
import random

import agent
import world
import species

pygame.init()
screen = pygame.display.set_mode((1280, 720))
clock = pygame.time.Clock()
running = True
dt = 0

all_images = dict()

species_dir = Path("Species")

all_species = list()
for i in species_dir.iterdir():
    this_species = species.from_json(json.load(i.open()))
    all_species.append(this_species)

    if this_species.sprite_path not in all_images.keys():
        all_images[this_species.sprite_path] = pygame.image.load("Sprites/" + this_species.sprite_path)

print("Species:")
print(species)

#agent_dir = Path("Agents")

#initial_agents = list()
#for i in agent_dir.iterdir():
#    initial_agents.append(agent.from_json(json.load(i.open())))

#print("Initial Agents:")
#print(initial_agents)

proc_agents = [agent.Agent(name=x.name, 
                           x=random.randint(0, 20),
                           y=random.randint(0, 20),
                           species=x) for x in random.choices(all_species, k=5)]

world = world.World(agents=proc_agents,
                    locations=None)

player_pos = pygame.Vector2(screen.get_width() / 2, screen.get_height() / 2)

while running:
    # poll for events
    # pygame.QUIT event means the user clicked X to close your window
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # fill the screen with a color to wipe away anything from last frame
    screen.fill("black")

    for i in world.agents:
        screen.blit(all_images[i.species.sprite_path], (i.x*100, i.y*100))

    pygame.draw.circle(screen, "red", player_pos, 40)

    screen.blit(all_images[this_species.sprite_path], (20, 20))

    # flip() the display to put your work on screen
    pygame.display.flip()

    # limits FPS to 60
    # dt is delta time in seconds since last frame, used for framerate-
    # independent physics.
    dt = clock.tick(60) / 1000

    world.run()

pygame.quit()




