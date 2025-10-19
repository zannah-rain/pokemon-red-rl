class Location:

    def __init__(self,
                 name: str):
        self.name = name


def from_json(x: dict) -> Location:
    return Location(name=x["name"])
