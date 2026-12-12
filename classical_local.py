# -*- coding: utf-8 -*-
"""Regression and machine-learning predictors.

Direct OLS and log-FGLS predictions are returned in minutes.
Regression feature selection uses training data.
"""
import os,sys,warnings
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from scipy.stats import t as tdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.model_selection import KFold
from sklearn.linear_model import LassoCV
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern,RBF
def metric_dict(y,p):
    from sklearn.metrics import r2_score
    y,p=np.asarray(y),np.asarray(p)
    return {'start_rmse_min':float(np.sqrt(np.mean((y[:,0]-p[:,0])**2))),
            'end_rmse_min':float(np.sqrt(np.mean((y[:,1]-p[:,1])**2))),
            'start_r2':float(r2_score(y[:,0],p[:,0])),
            'end_r2':float(r2_score(y[:,1],p[:,1])),
            'total_rmse_min':float(np.sqrt(np.mean((y-p)**2))),
            'total_r2_pooled':float(r2_score(y.ravel(),p.ravel())),
            'mean_r2':float(r2_score(y,p,multioutput='uniform_average')),
            'negative_start_rate':float(np.mean(p[:,0]<0)),
            'order_violation_rate':float(np.mean(p[:,1]<p[:,0]))}
class Regression:
    def __init__(self,targets,log):self.targets=targets;self.log=log
    def predict(self,x):
        out=[]
        for d in self.targets:
            z=d['poly'].transform(d['scaler'].transform(x))
            yp=np.c_[np.ones(len(z)),z[:,d['sel']]]@d['beta']
            out.append(np.exp(yp)*10 if self.log else yp*10)
        return np.stack(out,axis=1)
class Scaled:
    def __init__(self,estimators,xsc=None,ysc=None):self.estimators=estimators;self.xsc=xsc;self.ysc=ysc
    def predict(self,x):
        z=self.xsc.transform(x) if self.xsc is not None else x
        p=np.column_stack([m.predict(z) for m in self.estimators])
        return self.ysc.inverse_transform(p) if self.ysc is not None else p
def poly_transform(x):
    sc=StandardScaler().fit(x);p=PolynomialFeatures(degree=3,include_bias=False)
    z=p.fit_transform(sc.transform(x))
    return sc,p,z
def ols(d,y,weights=None):
    if weights is None:return np.linalg.lstsq(d,y,rcond=1e-10)[0]
    w=np.clip(weights,1e-6,1e6)
    return np.linalg.lstsq(d*np.sqrt(w)[:,None],y*np.sqrt(w),rcond=1e-10)[0]
def design(z,s):return np.c_[np.ones(len(z)),z[:,s]]
def forward_select(x,y,z):
    # Forward selection of third-degree polynomial features using five-fold CV and BIC.
    current=list(range(x.shape[1]));remaining=[i for i in range(z.shape[1]) if i not in current]
    history=[]
    def scores(sel):
        dd=design(z,sel);beta=ols(dd,y);res=y-dd@beta
        bic=len(y)*np.log(max(np.mean(res**2),1e-12))+dd.shape[1]*np.log(len(y))
        fold_rmse=[]
        for ti,vi in KFold(5,shuffle=True,random_state=42).split(x):
            sc,p,zt=poly_transform(x[ti]);zv=p.transform(sc.transform(x[vi]))
            val=design(zv,sel)@ols(design(zt,sel),y[ti])
            fold_rmse.append(np.mean((y[vi]-val)**2))
        return bic,float(np.mean(fold_rmse))
    bic,cv=scores(current);history.append((current.copy(),bic,cv))
    for k in range(10):
        candidates=[]
        for candidate in remaining:
            sel=current+[candidate];d=design(z,sel);coef=ols(d,y);r=y-d@coef
            df=max(1,len(y)-d.shape[1]);cov=np.linalg.pinv(d.T@d)
            stderr=np.sqrt(max(float(np.sum(r**2))/df,1e-16)*max(cov[-1,-1],1e-16))
            pval=float(2*tdist.sf(abs(coef[-1]/stderr),df))
            if pval < .05:
                bic1,cv1=scores(sel)
                candidates.append((cv1,bic1,candidate))
        if not candidates:break
        cv1,bic1,choice=min(candidates)
        if cv1>=history[-1][2]:break
        current.append(choice);remaining.remove(choice);history.append((current.copy(),bic1,cv1))
    # Select by mean BIC and cross-validation MSE rank.
    from scipy.stats import rankdata
    values=np.array([[v[1],v[2]] for v in history])
    rk=np.mean(np.column_stack([rankdata(values[:,0]),rankdata(values[:,1])]),axis=1)
    return history[int(np.argmin(rk))][0]
def fit_predict(method,params,xtrain,ytrain_min,xtest,seed=0):
    x,y=np.asarray(xtrain,float),np.asarray(ytrain_min,float)
    xt=np.asarray(xtest,float)
    if method in ('Stepwise_direct','Stepwise_log','Lasso_direct','Lasso_log'):
        log=method.endswith('_log');targets=[]
        for j in range(2):
            valid=y[:,j]>0 if log else np.ones(len(y),bool)
            xx=x[valid];yy=y[valid,j]/10
            if log:yy=np.log(yy)
            sc,po,z=poly_transform(xx)
            if method.startswith('Stepwise'):
                sel=forward_select(xx,yy,z)
            else:
                alphas=np.logspace(-6,2,80) if log else np.logspace(-2,4,80)
                with warnings.catch_warnings():warnings.simplefilter('ignore')
                m=LassoCV(alphas=alphas,cv=KFold(5,shuffle=True,random_state=42),
                          max_iter=30000,tol=1e-4,random_state=42,n_jobs=1).fit(z,yy)
                sel=np.flatnonzero(np.abs(m.coef_)>1e-6).tolist()
            d=design(z,sel);beta=ols(d,yy)
            if log:
                # One-step FGLS using training residuals.
                res=yy-d@beta
                vz=np.c_[np.ones(len(z)),z]
                bvar=ols(vz,np.log(np.maximum(res**2,1e-9)))
                weights=np.exp(-np.clip(vz@bvar,-20,20))
                beta=ols(d,yy,weights)
            targets.append(dict(scaler=sc,poly=po,sel=sel,beta=beta,n_fit=int(valid.sum())))
        mdl=Regression(targets,log)
    elif method in ('RBF_SVR','GPR'):
        xs=StandardScaler().fit(x);ys=StandardScaler().fit(y)
        xx=xs.transform(x);yy=ys.transform(y);models=[]
        for j in range(2):
            if method=='RBF_SVR':m=SVR(kernel='rbf',**params)
            else:m=GaussianProcessRegressor(kernel=Matern(length_scale=params['length_scale'],nu=2.5),
                              alpha=params['noise'],optimizer=None,random_state=seed)
            m.fit(xx,yy[:,j]);models.append(m)
        mdl=Scaled(models,xs,ys)
    elif method=='XGBoost':
        from xgboost import XGBRegressor
        ms=[XGBRegressor(**params,objective='reg:squarederror',tree_method='hist',n_jobs=1,random_state=seed).fit(x,y[:,j]) for j in range(2)]
        mdl=Scaled(ms)
    else:raise ValueError(method)
    return mdl.predict(xt),mdl
def model_metadata(model):return {}
