"""Small-scale synthetic data test."""
import numpy as np
from tgsc import DEFAULT,identify_hybrid,candidate_configs
from analysis import association,predict,joint_interval

def demo():
    t=np.linspace(0,360,40)
    curves=np.array([np.interp(t,[0,80+i*4,110+i*4,210+i*4,360],[-8+i*.2,-1.7,-.45,.1,4]) for i in range(6)])
    return t,curves

if __name__=="__main__":
    t,curves=demo()
    for c in curves:
        s,e,*_=identify_hybrid(t,c,DEFAULT)
        assert 0<=s<e<len(t)
    assert len(candidate_configs())==960
    rng=np.random.default_rng(8)
    x=rng.uniform([-15,300,3],[-2,1800,11],size=(12,3))
    y=np.column_stack([100-2*x[:,0]+rng.normal(size=12),220-2*x[:,0]+rng.normal(size=12)])
    r,v=association(x,y[:,1]);assert len(r)==12 and np.isfinite(v).all()
    p=predict("GPR",{"length_scale":3.0,"noise":.0001},x,y,x[:2])
    assert p.shape==(2,2) and np.isfinite(p).all()
    lower,upper,q=joint_interval(y,y+2,p,.90)
    assert np.isfinite(q) and np.all(upper>=lower)
    print("PASS: six synthetic curves, association, GPR fit, joint interval")
