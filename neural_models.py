import random, copy
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Network(nn.Module):
    def __init__(self,cfg,outputs=2):
        super().__init__();layers=[];prev=3
        for width in cfg['widths']:
            layers+=[nn.Linear(prev,width),nn.LayerNorm(width),nn.LeakyReLU()]
            if cfg['dropout']:layers.append(nn.Dropout(cfg['dropout']))
            prev=width
        layers.append(nn.Linear(prev,outputs));self.net=nn.Sequential(*layers)
    def forward(self,x):return self.net(x)

class Predictor:
    def __init__(self,model,sx,sy,cfg):self.model=model;self.sx=sx;self.sy=sy;self.cfg=cfg
    def predict(self,x):
        self.model.eval()
        with torch.no_grad():p=self.model(torch.tensor(self.sx.transform(x),dtype=torch.float32,device=DEVICE)).cpu().numpy()
        return self.sy.inverse_transform(p).astype(float)
    def save(self,path):
        torch.save(dict(state={k:v.cpu() for k,v in self.model.state_dict().items()},cfg=self.cfg,
                        xmean=self.sx.mean_,xscale=self.sx.scale_,ymean=self.sy.mean_,yscale=self.sy.scale_),path)

def fit(cfg,x,y,seed=0,validation=None,epochs=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    sx=StandardScaler().fit(x);sy=StandardScaler().fit(y)
    xx=sx.transform(x);yy=sy.transform(y)
    if cfg.get('augment',False):
        rng=np.random.default_rng(seed+909)
        xx=np.vstack([xx,xx+rng.normal(0,cfg.get('noise',.005),xx.shape)])
        yy=np.vstack([yy,yy])
    xt=torch.tensor(xx,dtype=torch.float32,device=DEVICE);yt=torch.tensor(yy,dtype=torch.float32,device=DEVICE)
    model=Network(cfg,y.shape[1]).to(DEVICE)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    if validation is not None:
        vx,vy=validation;vxt=torch.tensor(sx.transform(vx),dtype=torch.float32,device=DEVICE)
        vyt=torch.tensor(vy,dtype=torch.float32,device=DEVICE)
    ym=torch.tensor(sy.mean_,dtype=torch.float32,device=DEVICE);ys=torch.tensor(sy.scale_,dtype=torch.float32,device=DEVICE)
    best=float('inf');best_epoch=1;best_state=None;patience=0
    total=int(epochs or cfg.get('max_epochs',400));batch=cfg['batch_size'];history=[]
    for epoch in range(1,total+1):
        model.train();order=torch.randperm(len(xt),device=DEVICE)
        for ids in order.split(batch):
            pred=model(xt[ids]);loss=((pred-yt[ids])**2).mean()
            if cfg.get('constraint',0)>0 and y.shape[1]==2:
                physical=pred*ys+ym
                penalty=(torch.relu(-physical[:,0])**2+torch.relu(physical[:,0]-physical[:,1])**2).mean()/torch.mean(ys**2)
                loss=loss+cfg['constraint']*penalty
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if validation is not None:
            model.eval()
            with torch.no_grad():score=float(torch.sqrt(torch.mean((model(vxt)*ys+ym-vyt)**2)))
            if score<best-1e-6:
                best=score;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());patience=0
            else:patience+=1
            if epoch%25==0:history.append([epoch,score])
            if epoch>=50 and patience>=cfg.get('patience',40):break
    if validation is not None:model.load_state_dict(best_state)
    return Predictor(model,sx,sy,cfg),dict(best_epoch=best_epoch if validation is not None else total,
        validation_rmse=best if validation is not None else None,epochs_run=epoch,history=history)

def candidate_configs():
    rng=np.random.default_rng(20261024)
    out=[dict(widths=[256],dropout=.1,lr=.01,weight_decay=0,batch_size=16,augment=True,noise=.005),
         dict(widths=[128,64],dropout=0,lr=.001,weight_decay=1e-5,batch_size=64,augment=False,noise=.005)]
    widths=[[32],[64],[128],[256],[64,64],[128,64],[256,128]]
    while len(out)<30:
        c=dict(widths=widths[int(rng.integers(len(widths)))],dropout=float(rng.choice([0,.1,.3])),lr=float(rng.choice([.0005,.001,.003,.01])),
               weight_decay=float(rng.choice([0,1e-5,1e-3])),batch_size=int(rng.choice([32,64,128])),augment=bool(rng.integers(2)),noise=.005)
        if c not in out:out.append(c)
    return out
