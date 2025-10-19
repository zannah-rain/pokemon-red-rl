
class Species:

    def __init__(self,
                 name: str,
                 sprite_path: str):
        
        self.name = name
        self.sprite_path = sprite_path


def from_json(x: dict) -> Species:
    return Species(name=x["name"], sprite_path=x["sprite"])
