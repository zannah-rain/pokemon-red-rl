# Actions fit into a few subclasses
# 
# Actions possible in the overworld
# Actions possible in battle
# Actions possible in sex
#
# Actions have a couple useful methods:
# run the action
# evaluate the action
# print the action

class Action:

    def __init__(self,
                 name: str,
                 action_class: str,
                 evaluation_function: callable,
                 run_function: callable) -> None:
        self.name = name
        self.action_class = action_class
        self.evaluation_function = evaluation_function
        self.run_function = run_function

    def evaluate(self, )
