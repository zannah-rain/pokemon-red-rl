import species

class Agent:

    def __init__(self,
                 name: str,
                 x: int,
                 y: int,
                 species: species.Species):

        self.name = name

        self.x = x
        self.y = y

        self.species = species

    def __str__(self) -> str:
        return self.name
    
    def __repr__(self) -> str:
        return self.__str__()


def from_json(x: dict) -> Agent:
    return Agent(name=x["name"], x=x["x"], y=x["y"], species=species.get_species(x["species"]))
