from memory import Add, NoOp, Update


class NeverWrite:
    def choose(self, state):
        return NoOp()

 
class AlwaysWrite:
    def choose(self, state):
        if state.candidate is None:
            return NoOp()
        if state.memory.is_full():
            return Update(state.memory.oldest_slot(), state.candidate)
        return Add(state.candidate)


class LearnedWriter:
    def choose(self, state):
        raise NotImplementedError("Train the write policy first.")
    
    # def __init__(self, checkpoint="results/ppo/latest", horizon=Config.horizon):
    #     from ppo import PPOWriter
    #     self.writer = PPOWriter(checkpoint, horizon)

    # def choose(self, state):
    #     return self.writer.choose(state)
    

WRITERS = {"never": NeverWrite, "always": AlwaysWrite, "learned": LearnedWriter}
