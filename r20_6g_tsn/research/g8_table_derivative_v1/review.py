"""NumPy node-by-node derivative accumulation, independent of Torch chain code."""
import numpy as np

def jacobian(module,arrays,data):
    policy=type(module).__name__=='Policy';a=9 if policy else 1;n=len(data['x']);result=[]
    for b in range(n):
        actions=[]
        mean=data['x'][b,data['present'][b]].mean(axis=0)
        for j in range(a):
            if policy and not data['mask'][b,j]:
                actions.append(np.zeros(sum(p.numel() for p in module.parameters())));continue
            tables=[]
            for label,width in [('packet',18),('flow',21)]:
                if module.mode=='original_information':x=np.zeros((16 if label=='packet' else 8,width))
                else:
                    idx=np.flatnonzero(data[label+'_present'][b]);x=data[label+'_base'][b,idx]
                    if label=='packet':
                        own=int(data['candidate_packet'][b,j]) if policy else -1;fid=int(data['candidate_flow'][b,j]) if policy else -1
                        x=np.column_stack((x,(idx==own)&(own>=0),(data['packet_flow'][b,idx]==fid)&(fid>=0)))
                    else:
                        fid=int(data['candidate_flow'][b,j]) if policy else -1;x=np.column_stack((x,(idx==fid)&(fid>=0)))
                h=np.tanh(x@arrays[label+'.0.weight'].T+arrays[label+'.0.bias'])
                z=np.tanh(h@arrays[label+'.2.weight'].T+arrays[label+'.2.bias'])
                tables.append((label,x,h,z))
            base=np.concatenate((data['x'][b,j],mean)) if policy else mean
            joined=np.concatenate((base,*[t[3].sum(axis=0) for t in tables]))
            h=np.tanh(arrays['head.0.weight']@joined+arrays['head.0.bias'])
            z=np.tanh(arrays['head.2.weight']@h+arrays['head.2.bias'])
            dz=(1-z*z)*arrays['head.4.weight'][0]
            dh=(arrays['head.2.weight'].T@dz)*(1-h*h)
            input_grad=arrays['head.0.weight'].T@dh
            blocks=[];offset=len(base)
            for label,x,u,y in tables:
                w0=np.zeros_like(arrays[label+'.0.weight']);b0=np.zeros_like(arrays[label+'.0.bias']);w2=np.zeros_like(arrays[label+'.2.weight']);b2=np.zeros_like(arrays[label+'.2.bias'])
                for node in range(len(x)):
                    dy=(1-y[node]*y[node])*input_grad[offset:offset+16]
                    du=(arrays[label+'.2.weight'].T@dy)*(1-u[node]*u[node])
                    w0+=np.outer(du,x[node]);b0+=du;w2+=np.outer(dy,u[node]);b2+=dy
                blocks.extend((w0.ravel(),b0,w2.ravel(),b2));offset+=16
            blocks.extend((np.outer(dh,joined).ravel(),dh,np.outer(dz,h).ravel(),dz,z,np.ones(1)))
            actions.append(np.concatenate(blocks))
        result.append(actions if policy else actions[0])
    return np.array(result)
