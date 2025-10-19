from typing import List

import agent

class World:

    def __init__(self,
                 agents: List[agent.Agent],
                 locations: list):
        self.agents = agents
        self.locations = locations

    def run(self) -> None:
        print("---")
        print("A new day begins...")
        for i in self.agents:
            print(i.name)
