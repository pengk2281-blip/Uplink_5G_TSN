"""A complete offset policy executable; fidelity status is reviewed separately."""
from .fifo import FIFO
from .fdrs_contract import LocalAllocatedWindow, GatewayDecision, load_contract


class PaperFDRS(FIFO):
    """Fixed shared radio selection plus the paper's actual gateway control."""
    complexity = 'DRQN O(hidden^2 + input*hidden + actions*hidden); own matrix O(M*elapsed cycles)'

    def __init__(self, interpretation, *, seed=42, checkpoint=None, epsilon=0):
        from baseline_training.fdrs_runtime import InjectorPolicy
        settings = load_contract()
        self.name = 'FDRS_'+interpretation[-1]
        self.interpretation = interpretation
        self.gateway_horizon = settings['horizon_slots']['value']
        self.window = LocalAllocatedWindow(horizon=self.gateway_horizon,interpretation=interpretation)
        self.learner = InjectorPolicy(settings,seed=seed,checkpoint=checkpoint)
        self.epsilon = epsilon
        self.samples = []

    def select_gateway(self, context):
        observation = self.window.observation(context)
        offset = self.learner.choose(observation,epsilon=self.epsilon)
        overflow = self.window.reserve(offset) if offset>=0 else False
        self.samples.append({'packet_id':context.packet_id,'tick':context.tick,
                             'observation':list(observation),'offset':offset,
                             'predicted_constraint_violation':overflow,
                             **self.learner.last_sample})
        return GatewayDecision(context.packet_id,offset)
