"""FDRS DRQN/QMIX paper reimplementation with explicit interpretation settings.

References: FDRS Fig2/TableI; QMIX authors' PyMARL RNNAgent/QMixer.
Not an official FDRS model; training/reproduction choices live in JSON.
"""
import hashlib
import json
from pathlib import Path
import random
import torch
from torch import nn


class RecurrentInjector(nn.Module):
    def __init__(self, input_dim, actions, hidden=128):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden)
        self.memory = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, actions)
        self.hidden_dim = hidden

    def forward(self, observations, memory):
        next_memory = self.memory(torch.relu(self.encoder(observations)), memory)
        return self.head(next_memory), next_memory


class MonotonicMixer(nn.Module):
    def __init__(self, state_dim, agents=1, mixing=64, hyper=128):
        super().__init__()
        self.agents, self.mixing = agents, mixing
        self.weights1 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, agents*mixing))
        self.weights2 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, mixing))
        self.bias = nn.Linear(state_dim, mixing)
        self.value = nn.Sequential(nn.Linear(state_dim, mixing), nn.ReLU(), nn.Linear(mixing, 1))

    def forward(self, values, states):
        shape = values.shape[:-1]
        states = states.reshape(-1, states.shape[-1])
        values = values.reshape(-1,1,self.agents)
        w1 = self.weights1(states).abs().reshape(-1,self.agents,self.mixing)
        hidden = torch.nn.functional.elu(torch.bmm(values,w1)+self.bias(states).unsqueeze(1))
        result = torch.bmm(hidden,self.weights2(states).abs().reshape(-1,self.mixing,1))
        result = result+self.value(states).unsqueeze(1)
        return result.reshape(*shape,1)


class InjectorPolicy:
    def __init__(self, settings, *, seed, checkpoint=None):
        self.settings, self.horizon = settings, settings['horizon_slots']['value']
        torch.set_num_threads(1)
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.observation_dim = 4+self.horizon
        self.input_dim = self.observation_dim+self.horizon+1
        self.network = RecurrentInjector(self.input_dim,self.horizon)
        self.hidden = torch.zeros(1,128)
        self.previous_action = torch.zeros(1,self.horizon)
        self.last_sample = None
        if checkpoint:
            data = torch.load(checkpoint,map_location='cpu',weights_only=True)
            if data['horizon'] != self.horizon:
                raise ValueError('checkpoint action/state shape differs from deployment contract')
            contract = settings.get('_contract_sha256')
            if contract and data.get('contract_sha256') != contract:
                raise ValueError('checkpoint was trained under a different bound contract')
            self.network.load_state_dict(data['injector'])
        self.network.eval()

    def choose(self, observation, *, epsilon=0.0):
        with torch.no_grad():
            x = torch.cat((torch.tensor([observation],dtype=torch.float32),self.previous_action,
                           torch.ones(1,1)),dim=-1)
            q, next_hidden = self.network(x,self.hidden)
            index = self.rng.randrange(self.horizon) if self.rng.random()<epsilon else int(q.argmax(-1).item())
            self.last_sample = {'input':x[0].tolist(),'hidden_before':self.hidden[0].tolist(),
                                'action_index':index, 'q_values':q[0].tolist()}
            self.hidden = next_hidden
            self.previous_action = torch.nn.functional.one_hot(torch.tensor([index]),self.horizon).float()
            return index-1

    def save(self, path, mixer=None):
        data = {'injector':self.network.state_dict(),'horizon':self.horizon}
        if mixer is not None:
            data['mixer'] = mixer.state_dict()
        torch.save(data,path)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
