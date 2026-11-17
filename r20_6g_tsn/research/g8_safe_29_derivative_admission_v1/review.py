import numpy as np


def jacobian(arrays,prefix,inputs):
    w0=arrays[prefix+'net.0.weight'];b0=arrays[prefix+'net.0.bias']
    w1=arrays[prefix+'net.2.weight'];b1=arrays[prefix+'net.2.bias'];w2=arrays[prefix+'net.4.weight']
    first=np.tanh(inputs@w0.T+b0);second=np.tanh(first@w1.T+b1)
    second_slope=(1-second*second)*w2
    first_slope=(second_slope@w1)*(1-first*first)
    return np.concatenate([(first_slope[:,:,None]*inputs[:,None,:]).reshape(len(inputs),-1),first_slope,
                           (second_slope[:,:,None]*first[:,None,:]).reshape(len(inputs),-1),second_slope,
                           second,np.ones((len(inputs),1))],axis=1)
