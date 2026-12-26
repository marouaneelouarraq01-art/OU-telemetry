import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL="https://raw.githubusercontent.com/vega/vega-datasets/main/data/weather.csv"
df=pd.read_csv(URL,parse_dates=["date"])
X=df.pivot(index="date",columns="location",values="temp_max").dropna()

# 1. remove the yearly season (OU assumes a constant long-term mean)
t=2*np.pi*X.index.dayofyear.values/365.25
A=np.column_stack([np.ones(len(X)),np.cos(t),np.sin(t)])
season=A@np.linalg.lstsq(A,X.values,rcond=None)[0]
Y=X.values-season

# 2. fit each OU separately (exact discretisation: AR(1), dt = 1 day)
res=[]
for i,city in enumerate(X.columns):
    y=Y[:,i]
    B=np.column_stack([np.ones(len(y)-1),y[:-1]])
    c,phi=np.linalg.lstsq(B,y[1:],rcond=None)[0]
    e=y[1:]-B@[c,phi]
    theta=-np.log(phi); mu=c/(1-phi); sigma=e.std()*np.sqrt(2*theta/(1-phi**2))
    res.append(e)
    print(f"{city}: theta={theta:.3f}/day mu={mu:.2f} sigma={sigma:.2f} half-life={np.log(2)/theta:.2f} days")

# 3. correlations
r=[np.corrcoef(Z[:,0],Z[:,1])[0,1] for Z in (X.values,Y,np.column_stack(res))]
print("n=",len(X),X.columns.tolist(),"raw, deseasonalised, residual corr:",np.round(r,3))

fig,ax=plt.subplots(3,1,figsize=(10,11))
for i,c in enumerate(X.columns):
    ax[0].plot(X.index,X[c],lw=.7,label=c); ax[0].plot(X.index,season[:,i],"k",lw=1)
    ax[1].plot(X.index,Y[:,i],lw=.7,label=c)
ax[0].set_title("Raw temperature and seasonal mean"); ax[1].set_title("After removing the season (OU fitted on this)")
ax[0].legend(); ax[1].legend()
ax[2].scatter(res[0],res[1],s=8); ax[2].set_title(f"OU residuals, correlation = {r[2]:.2f}")
ax[2].set_xlabel(X.columns[0]); ax[2].set_ylabel(X.columns[1])
plt.tight_layout(); plt.savefig("ou_plots.png",dpi=130)