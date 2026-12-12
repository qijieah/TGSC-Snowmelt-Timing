"""Association analysis, model prediction, adaptation and joint conformal intervals."""
import math
import numpy as np
from scipy.stats import pearsonr
from classical_local import fit_predict, metric_dict

def association(x,end_min):
    x=np.asarray(x,float);t=np.asarray(end_min,float)
    if x.shape!=(len(t),3) or len(t)<=5 or np.any(t<=0):raise ValueError("Need three inputs and positive physical times")
    out=[]
    for j in range(3):
        z=np.c_[np.ones(len(t)),np.delete(x,j,axis=1)]
        def residual(v):return v-z@np.linalg.lstsq(z,v,rcond=None)[0]
        for name,y in [("time",t),("log_time",np.log(t))]:
            for kind,r,k in [("Pearson",pearsonr(x[:,j],y)[0],0),("Partial",pearsonr(residual(x[:,j]),residual(y))[0],2)]:
                f=np.arctanh(np.clip(r,-1+1e-15,1-1e-15))
                lo,hi=np.tanh(f+np.array([-1,1])*1.959963984540054/np.sqrt(len(t)-k-3))
                out.append(dict(feature=j,target=name,method=kind,r=float(r),ci_low=float(lo),ci_high=float(hi)))
    return out,np.diag(np.linalg.inv(np.corrcoef(x.T)))

def predict(method,params,x,y,x_eval,seed=0,epochs=None):
    if method=="MLP":
        from neural_models import fit
        model,_=fit(params,x,y,seed=seed,epochs=epochs)
        return model.predict(x_eval)
    return fit_predict(method,params,x,y,x_eval,seed=seed)[0]

def incremental_fit(method,params,x,y,pool_x,pool_y,selected,x_eval,seed=0,epochs=None):
    selected=np.asarray(selected,dtype=int)
    return predict(method,params,np.vstack([x,pool_x[selected]]),np.vstack([y,pool_y[selected]]),x_eval,seed,epochs)

def joint_interval(calibration_y,calibration_prediction,prediction,confidence=.90):
    scores=np.max(np.abs(np.asarray(calibration_y)-calibration_prediction),axis=1)
    n=len(scores)
    if not 0<confidence<1 or n==0:raise ValueError("Invalid calibration")
    rank=math.ceil((n+1)*confidence)
    q=float(np.sort(scores)[rank-1]) if rank<=n else float("inf")
    return np.asarray(prediction)-q,np.asarray(prediction)+q,q

def joint_coverage(y,lower,upper):
    return float(np.mean(np.all((y>=lower)&(y<=upper),axis=1)))


def predict_frozen(path, x):
    """Predict with a frozen model using features in original training coordinates."""
    from pathlib import Path
    path=Path(path)
    x=np.asarray(x,float)
    if path.suffix==".pth":
        import torch
        from neural_models import Network
        saved=torch.load(str(path),map_location="cpu",weights_only=False)
        model=Network(saved["cfg"])
        model.load_state_dict(saved["state"])
        model.eval()
        with torch.no_grad():
            z=torch.tensor((x-saved["xmean"])/saved["xscale"],dtype=torch.float32)
            return model(z).numpy()*saved["yscale"]+saved["ymean"]
    import joblib
    return joblib.load(path).predict(x)
