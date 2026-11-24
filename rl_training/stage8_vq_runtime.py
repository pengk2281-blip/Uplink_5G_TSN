"""Only input width and declared VQ labels differ; inherit frozen PPO update."""
import hashlib
import io
import torch
from .ppo_runtime import PPO
from r20_6g_tsn.rl.interfaces import load_rl_config


class Stage8PPO(PPO):
    def __init__(self, variant, *, seed=42):
        if variant not in ('A','A_pad','B','C','C_calibrated'):
            raise ValueError('invalid Stage8 variant')
        self.variant=variant
        c=load_rl_config()
        if variant!='A':c['observation_dim']=45
        super().__init__(c,seed=seed)

    def save(self,path,bindings):
        payload={'format':'G8-VQ-PPO-v1','variant':self.variant,'config':self.config,
            'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),
            'rng':torch.get_rng_state(),'seed':self.seed,'updates':self.updates,
            'bindings':bindings,'torch_version':str(torch.__version__),
            'checkpoint_selection':'last_not_best','virtual_queue':self.variant not in ('A','A_pad')}
        buffer=io.BytesIO();torch.save(payload,buffer);path.write_bytes(buffer.getvalue())
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    @classmethod
    def load(cls,path,*,expected_bindings):
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data.get('format')!='G8-VQ-PPO-v1' or data['bindings']!=expected_bindings:
            raise ValueError('foreign Stage8 checkpoint/bindings')
        obj=cls(data['variant'],seed=data['seed'])
        if data['config']!=obj.config:raise ValueError('frozen PPO numerical configuration changed')
        obj.model.load_state_dict(data['model']);obj.optimizer.load_state_dict(data['optimizer'])
        obj.updates=data['updates'];torch.set_rng_state(data['rng'])
        return obj
