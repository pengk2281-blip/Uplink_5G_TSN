"""Forward-only structured actor. No optimizer/trainer dependency.

Separate physical learned utility and exact, monotone VQ/opportunity contraction.
The encoders' outputs are never concatenated into an undifferentiated MLP.
"""
import hashlib
from pathlib import Path
from time import perf_counter_ns
import torch
from torch import nn
from r20_6g_tsn.structured_rl.contracts import load_settings


def parameter_hash(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class StructuredActor(nn.Module):
    def __init__(self, seed=None, settings=None):
        super().__init__(); self.settings = settings or load_settings()
        self.seed = self.settings['actor']['initial_seed'] if seed is None else seed
        # Do not alter the global initialization RNG used by frozen experiments.
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            self.physical_encoder = nn.Sequential(nn.Linear(20, 32), nn.Tanh(),
                                                  nn.Linear(32, 16), nn.Tanh()).double()
            self.utility_head = nn.Linear(16, 1).double()
            nn.init.zeros_(self.utility_head.weight); nn.init.zeros_(self.utility_head.bias)
        self.generator = torch.Generator(device='cpu').manual_seed(self.seed)

    def physical_features(self, obs, O, context):
        model_period = self.settings['ticks_per_ms']; cqf = self.settings['receiver_cycle_ticks']
        pp = {p.packet_id: p for p in obs.packets}; fv = {v.contract.flow_id: v for v in obs.flows}
        candidates = {p.packet_id: p for p in context.candidates}
        out = []
        for a, h in zip(O.action_ids, O.H):
            if a == 'idle':
                out.append([0.0]*20); continue
            p = pp[a]; v = fv[p.flow_id]; c = v.contract; D = max(1, p.deadline-p.generation)
            out.append([(obs.tick-p.generation)/D, (p.deadline-obs.tick)/D,
                (p.ready-obs.tick)/model_period, p.attempts/2, h[0]/2, h[1]/2,
                candidates[a].pdu_bits/max(1, context.budget_bits), p.generation % c.period_ticks/c.period_ticks,
                obs.tick % model_period/model_period, (obs.tick-obs.cqf_phase_ticks) % cqf/cqf,
                obs.local_queue_count/16, float(c.has_time), float(c.epsilon), c.period_ticks/model_period,
                (c.survival_ticks or 0)/model_period,
                float(c.has_time and v.first_missed_deadline is not None and
                      v.watermark > v.first_missed_deadline+c.survival_ticks),
                v.pending_intervals/8, (obs.tick-v.watermark)/model_period,
                0 if v.last_timely_delivery is None else (obs.tick-v.last_timely_delivery)/c.period_ticks, 1.0])
        result = torch.tensor(out, dtype=torch.float64)
        if not torch.isfinite(result).all(): raise ValueError('nonfinite physical input')
        return result

    @staticmethod
    def constraint_encoder(obs):
        # Packet debt normalized by one packet; time debt normalized by T_i.
        q = torch.tensor([[float(v.Z), float(v.Y/v.contract.period_ticks) if v.contract.has_time else 0.0]
                          for v in obs.flows], dtype=torch.float64)
        mask = torch.tensor([v.contract.has_time for v in obs.flows], dtype=torch.bool)
        if not torch.isfinite(q).all() or (q < 0).any(): raise ValueError('invalid VQ input')
        return q, mask

    @staticmethod
    def opportunity_encoder(obs, O):
        if O.flow_ids != tuple(v.contract.flow_id for v in obs.flows):
            raise ValueError('flow coordinates disagree')
        x = torch.tensor([[float(x) for x in row] for row in O.delta_X], dtype=torch.float64)
        u = torch.tensor([[float(x/v.contract.period_ticks) for x, v in zip(row, obs.flows)]
                          for row in O.delta_U], dtype=torch.float64)
        if not torch.isfinite(x).all() or not torch.isfinite(u).all(): raise ValueError('nonfinite opportunity input')
        return x, u

    def forward(self, obs, O, context):
        begin = perf_counter_ns()
        physical = self.physical_features(obs, O, context)
        embedding = self.physical_encoder(physical)
        utility = self.utility_head(embedding).squeeze(-1)
        q, maskY = self.constraint_encoder(obs); x, u = self.opportunity_encoder(obs, O)
        # This explicit cross-flow contraction is the agreed guidance formula.
        contributions = x*q[:, 0] - u*q[:, 1]*maskY
        guidance = contributions.sum(-1)*self.settings['actor']['guidance_gain']
        scores = utility+guidance
        mask = torch.tensor(O.legal_mask, dtype=torch.bool)
        if not mask.any(): raise ValueError('idle must be legal when no candidate exists')
        if not torch.isfinite(scores).all(): raise ValueError('nonfinite action score')
        logits = scores.masked_fill(~mask, -torch.inf)
        probabilities = torch.softmax(logits, dim=0)
        if not torch.isfinite(probabilities).all(): raise ValueError('nonfinite probability')
        return dict(physical=physical, embedding=embedding, constraint=q, opportunity_X=x,
            opportunity_U=u, contributions=contributions, utility=utility, guidance=guidance,
            scores=scores, logits=logits, probabilities=probabilities, action_mask=mask,
            elapsed_ns=perf_counter_ns()-begin)

    def action(self, output, O, *, greedy=False):
        index = int(output['logits'].argmax()) if greedy else int(torch.multinomial(
            output['probabilities'], 1, generator=self.generator))
        return O.action_ids[index]

    def save_initial(self, path):
        path = Path(path)
        if path.exists(): raise FileExistsError('forward-only checkpoints never overwrite')
        torch.save(dict(schema='structured-forward-only-v1', seed=self.seed, settings=self.settings,
                        state_dict=self.state_dict(), generator=self.generator.get_state(),
                        parameter_hash=parameter_hash(self), optimizer_steps=0), path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load_initial(cls, path):
        raw = torch.load(path, map_location='cpu', weights_only=False)
        if raw['schema'] != 'structured-forward-only-v1' or raw['optimizer_steps'] != 0:
            raise ValueError('not a forward-only checkpoint')
        actor = cls(raw['seed'], raw['settings']); actor.load_state_dict(raw['state_dict'])
        actor.generator.set_state(raw['generator'])
        if parameter_hash(actor) != raw['parameter_hash']: raise ValueError('checkpoint parameter hash differs')
        return actor
