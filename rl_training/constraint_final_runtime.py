"""Same frozen PPO/GAE update, matched 35 inputs and bounded history prior."""
import hashlib
import io
import torch
from torch.distributions import Categorical
from .ppo_runtime import PPO, ActorCritic
from r20_6g_tsn.rl.interfaces import load_rl_config


def numerical_config():
    c = dict(load_rl_config()); c['observation_dim'] = 35
    return c


class HistoryActorCritic(ActorCritic):
    def forward(self, features, masks):
        if not masks.any(dim=-1).all():
            raise ValueError('no legal action')
        logits = self.actor(features)
        # Same coupling for all arms. L0/L1 have exactly zero history slots.
        prior = torch.cat((torch.zeros_like(features[..., :1]), features[..., 31:35]), dim=-1)
        logits = (logits+prior).masked_fill(~masks, float('-inf'))
        return Categorical(logits=logits), self.critic(features).squeeze(-1)


class ConstraintPPO(PPO):
    def __init__(self, *, seed=42):
        self.config = numerical_config(); self.seed = seed
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.manual_seed(seed)
        self.model = HistoryActorCritic(self.config).cpu()
        self.optimizer = torch.optim.Adam(self.model.parameters(),
            lr=self.config['learning_rate'], eps=self.config['adam_eps'])
        self.updates = 0

    def save(self, path, bindings):
        payload = dict(format='G8-CONSTRAINT-FINAL-v1', config=self.config, seed=self.seed,
            model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), rng=torch.get_rng_state(),
            updates=self.updates, bindings=dict(bindings), checkpoint_selection='last_not_best',
            torch_version=str(torch.__version__))
        buffer = io.BytesIO(); torch.save(payload, buffer); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buffer.getvalue())
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    @classmethod
    def load(cls, path, *, expected_bindings):
        p = torch.load(path, map_location='cpu', weights_only=True)
        if (p.get('format') != 'G8-CONSTRAINT-FINAL-v1' or p['config'] != numerical_config()
                or p['bindings'] != expected_bindings):
            raise ValueError('foreign/stale final checkpoint rejected')
        obj = cls(seed=p['seed']); obj.model.load_state_dict(p['model'])
        obj.optimizer.load_state_dict(p['optimizer']); obj.updates = p['updates']
        torch.set_rng_state(p['rng'])
        return obj
