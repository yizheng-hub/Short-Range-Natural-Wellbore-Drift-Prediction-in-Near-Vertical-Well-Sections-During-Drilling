from pathlib import Path
import pandas as pd
import numpy as np
folder=Path.cwd()
figdir=folder/'Figures'
figdir.mkdir(exist_ok=True)

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
mpl.rcParams.update({'font.family':'Times New Roman','font.size':10,'axes.titlesize':11.5,'axes.titleweight':'bold','axes.labelsize':10.5,'axes.linewidth':.65,'pdf.fonttype':42,'axes.axisbelow':True,'xtick.direction':'in','ytick.direction':'in','lines.linewidth':1.5})
blue,green,orange,red,gray='#482475','#225B91','#BC6500','#8C2748','#565961'
r=pd.read_csv(folder/'fixed_replay_predictions.csv')
s=pd.read_csv(folder/'robustness.csv')
w=pd.read_csv(folder/'robustness_wells.csv')
d=pd.read_csv(folder/'geometry.csv')
g=pd.read_csv(folder/'geometry_controls.csv')
lab=dict(zip(sorted(w.well.unique()),['W%02d'%i for i in range(1,17)]))

def start(titles):
 global fig,ax
 track=titles[-1]=='Well W04'
 density=titles[0]=='Eastward displacement'
 ratios=[1,1] if track else [1.14,1] if titles[0] in ('All wells, contribution','All wells, coverage') else [1,1.16] if titles[0]=='Survey spacing' else [1,1]
 fig,aa=plt.subplots(2,2,figsize=(7.55,5.68 if track else 5.84 if density else 5.68),gridspec_kw={'height_ratios':ratios})
 ax=aa.flatten()
 for j,(a,title_) in enumerate(zip(ax,titles)):
  a.set_title('('+chr(97+j)+') '+title_,pad=6)
  a.grid(False,which='both');a.minorticks_off()
  a.tick_params(labelsize=9)
  for sp in a.spines.values():sp.set_color('#606366')
 fig.subplots_adjust(left=.105,right=.977,top=.94,bottom=.145 if track else .145,hspace=.425 if track else .425,wspace=.305)
def line(a,x,y,c,m,l):
 a.plot(x,y,color=c,marker=m,ms=5,mec='white',mew=.45,label=l)
def done(i,legend=True):
 if not legend and str(i)!='3':fig.subplots_adjust(bottom=.11)
 if legend:
  handles={}
  for a in ax:
   for h,l in zip(*a.get_legend_handles_labels()):handles[l]=h
  fig.legend(handles.values(),handles.keys(),loc='lower center',ncol=min(len(handles),5),frameon=False,fontsize=9,bbox_to_anchor=(.52,.005))
 for a in ax:a.grid(False,which='both');a.minorticks_off()
 for ext in ['png','pdf']:fig.savefig(figdir/f'Figure_{i}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.055)
 plt.close(fig)
start(['Survey spacing','Common forecast origins','Horizontal path over 100 m','Propagation of the correction'])
a=ax[0];a.hist(d.horizon_m,bins=np.arange(27,31.21,.15),color=blue,edgecolor='white');a.set(xlabel='Measured-depth interval (m)',ylabel='Survey pairs')
a=ax[1];z=r.query("method=='raw' and mode=='whole' and step==0 and task==1").groupby('well').size();a.bar(range(16),z,color=[green if k in set(w[w['mode']=='later'].well) else blue for k in z.index]);a.set_xticks(range(16),[lab[k][1:] for k in z.index],fontsize=7);a.set(xlabel='Well number',ylabel='Origins')
a=ax[2]
def path(a,k):
 q=r.query("mode=='later' and step==0 and well==@k and method=='raw' and task==100").sort_values('start')
 row=q.iloc[len(q)//2];i=np.argmin(np.where(d.well_id_std==k,abs(d.MD-row.start),np.inf))
 z=d.iloc[i:i+4];H=np.linspace(0,100,101)
 p=np.vstack(([0,0],z[['truth_XE','truth_YN']].values.cumsum(0)*1000))
 u=z[['tangent_XE','tangent_YN']].values[0]*1000/z.horizon_m.iloc[0]
 T=H[:,None]*u
 M=T+(np.where(H<=30,H**2/30,2*H-30)/170)[:,None]*(row[['E','N']].values.astype(float)-T[-1])
 for v,c,l in [(T,gray,'Tangent'),(M,green,'Forecast')]:a.plot(*v.T,color=c,label=l,ls='--' if c==gray else '-',lw=1.7)
 a.plot(*p[:4].T,'o-',color=blue,ms=4,label='Survey')
 a.plot([p[3,0],row.obsE],[p[3,1],row.obsN],color=blue)
 a.scatter(row.obsE,row.obsN,s=61,marker='D',color=blue);a.scatter(*M[-1],marker='*',s=135,color=green,zorder=5)
 a.set_aspect('equal',adjustable='datalim');a.margins(.10);a.plot([M[-1,0],row.obsE],[M[-1,1],row.obsN],color=orange,lw=1.6,ls=':');a.set(xlabel='East displacement (mm)',ylabel='North displacement (mm)')
 a.xaxis.set_major_locator(MaxNLocator(5))
 if k in ('W08','W04'):
  a.scatter(0,0,s=38,color='black',marker='o',ec='white',zorder=9)
  a.annotate('Start',(0,0),xytext=(0,15) if k=='W08' else (-21,7),textcoords='offset points',fontsize=9)
  for end,txt,col,off in [(M[-1],'Forecast',green,(-26,-20) if k=='W08' else (9,-10)),((row.obsE,row.obsN),'Observed',blue,(-47,6) if k=='W08' else (7,7))]:
   a.annotate(txt,end,xytext=off,textcoords='offset points',fontsize=9,color=col,weight='bold')
  a.text(.045,.918,f'Position error: {row.endpoint:.0f} mm',transform=a.transAxes,fontsize=9)
  a.yaxis.set_major_locator(MaxNLocator(5))
path(a,'W15')
a=ax[3];H=np.arange(101)
for z,c,l,ls in [(H,gray,'linear','--'),(H**2/30,orange,'quadratic',':'),(np.where(H<=30,H**2/30,2*H-30),green,'piecewise','-')]:
 a.plot(H,z,color=c,ls=ls);a.text(96,z[-1]+5,l,ha='right',color=c,fontsize=9)
a.axvline(30,color=gray,lw=.8,ls=':');a.set(xlabel='Forecast distance (m)',ylabel='Correction factor (m)',ylim=(0,390))
done(1)
def sub(df,mode,st=False):
 return df[(df['mode']==mode)&df.task.isin([1,2,3] if st else [30,60,100])].sort_values('task')
start(['Fixed distances, all wells','Measured stations, all wells','Fixed distances, later wells','Measured stations, later wells'])
for j,a in enumerate(ax):
 z=sub(s[s.source=='archive'],'later' if j>=2 else 'whole',j%2)
 for i,t in enumerate(z.task):
  m='later' if j>=2 else 'whole'
  pool=r.query("mode==@m and task==@t and step==0")
  for key,c,off,l in [('tangent',blue,-.185,'Tangent'),('raw',green,.185,'Forecast')]:
   v=np.sort(pool[pool.method==key].endpoint.values)
   y=np.percentile(v,[5,10,25,50,75,90,95])
   pos=i+off
   a.vlines(pos,y[0],y[6],color=c,lw=1.65)
   for width,low,high in [(.105,1,5),(.26,2,4)]:
    a.fill_between([pos-width/2,pos+width/2],y[low],y[high],color=c,alpha=1)
   a.plot([pos-.13,pos+.13],[y[3]]*2,lw=1.655,color='white')
   a.scatter(pos,v.mean(),s=29,marker='D',facecolor='gold',ec='#161616',zorder=4,lw=.75)
   if i==0:a.plot([],[],lw=6,color=c,label=l)
  a.text(i,.915,f'{z.gain.iloc[i]:.2f}%',transform=a.get_xaxis_transform(),ha='center',weight='bold',fontsize=9)
 a.set_yscale('log');a.set_ylim(1.5,4500);a.set_yticks([2,5,10,30,100,300,1000],['2','5','10','30','100','300','1000'])
 a.set_xticks(range(3),z.task);a.set(xlabel='Station ahead' if j%2 else 'Distance (m)',ylabel='Endpoint error (mm)',xlim=(-.5,2.5))
 a.scatter([],[],s=29,marker='D',facecolor='gold',ec='#161616',label='Mean')
 a.plot([],[],ls='none',label='% = mean error reduction vs. tangent')
done(2)
start(['All wells, fixed distances','Later wells, fixed distances','All wells, measured stations','Later wells, measured stations'])
for j,a in enumerate(ax):
 for off,(k,l,c,m) in enumerate([('archive','Common origins',blue,'o'),('strict','Strict operating evidence',green,'s'),('minimum_curvature','Minimum curvature',orange,'^')]):
  z=sub(s[s.source==k],'later' if j%2 else 'whole',j>=2)
  a.errorbar(np.arange(3)+.18*(off-1),z.gain,yerr=[z.gain-z.lo,z.hi-z.gain],fmt=m,color=c,label=l,capsize=3,ms=6,lw=1.8)
 a.axhline(0,color=gray,lw=.7);a.set_xticks(range(3),z.task);a.set(xlabel='Station ahead' if j>=2 else 'Distance (m)',ylabel='Error reduction (%)',xlim=(-.5,2.5))
done('S3')
start(['All wells, 30 m','Later wells, 30 m','All wells, 100 m','Later wells, 100 m'])
for j,a in enumerate(ax):
 m='later' if j%2 else 'whole';t=30 if j<2 else 100
 q=r.query("mode==@m and task==@t and step==0")
 for k,c,l in [('tangent',blue,'Tangent'),('raw',green,'Forecast')]:
  x=np.sort(q[q.method==k].endpoint);y=np.arange(1,len(x)+1)*100/len(x)
  a.step(x,y,where='post',color=c,label=l,ls='--' if k=='tangent' else '-',lw=1.7,zorder=4 if k=='tangent' else 3)
  a.scatter(np.quantile(x,.9),90,color=c,s=19)
 a.set(xscale='log',xlabel='Endpoint error (mm)',ylabel='Cumulative share (%)',ylim=(0,104))
 a.axhline(90,ls=':',lw=.7,color=gray)
 a.text(.04,.88,'P90 (mm)\n'+ ' / '.join(f'{q[q.method==key].endpoint.quantile(.9):.0f}' for key in ['tangent','raw']),transform=a.transAxes,fontsize=8,va='top')
done('S4')

start(['All wells, first station','Later wells, first station','All wells, third station','Later wells, third station'])
for j,a in enumerate(ax):
 m='later' if j%2 else 'whole';t=1 if j<2 else 3
 z=w.query("mode==@m and source=='archive' and task==@t")
 z=z.sort_values('gain')
 y=np.arange(len(z));v=z.gain.to_numpy()
 for i,b in enumerate(z.itertuples()):
  col=green if b.gain>=0 else orange
  a.barh(i,b.gain,height=.64,color=col)
  a.plot([b.gain,b.gain],[i-.33,i+.33],color='#14243a',lw=1)
  a.text(1.02,i,f'{b.gain:+.1f}',transform=a.get_yaxis_transform(),va='center',fontsize=7.5,color=col)
 a.axvline(0,lw=.85,color=gray)
 a.axvline(z.gain.mean(),ls='--',color=blue,lw=1.1)
 a.set_yticks(y,[lab[k] for k in z.well],fontsize=7.5);a.tick_params(axis='y',pad=4)
 a.set_ylim(-.7,len(z)-.3);a.set_xlabel('Endpoint error reduction (%)')
fig.subplots_adjust(bottom=.105,hspace=.36,wspace=.345,left=.075,right=.927)
done(4,False)

start(['All wells, contribution','Later wells, contribution','All wells, distance error','Later wells, distance error'])
for j,a in enumerate(ax):
 z=sub(g,'later' if j%2 else 'whole')
 if j<2:
  x=np.arange(3);u=z.bearing.values;v=u+z.length.values
  for low,high,c,l in [(0,u,'#00645F','Bearing'),(u,v,'#C38B36','Length')]:
   a.bar(x,high-low,bottom=low,width=.52,color=c,edgecolor='white',lw=.55,label=l)
  for i in range(3):
   a.text(i,v[i]+.022*v.max(),f'{v[i]:.1f}',ha='center',fontsize=9,weight='bold')
   a.text(i+.31,u[i],f'{100*u[i]/v[i]:.0f}%',ha='left',va='center',fontsize=8.5,color='#00524D',weight='bold')
  a.set(ylim=(0,1.17*v.max()),ylabel='Endpoint error\nreduction (mm)',xlim=(-.5,2.79))
 else:
  m='later' if j%2 else 'whole'
  for key,c,off,l in [('tangent',blue,-.17,'Tangent'),('raw',green,.17,'Forecast')]:
   data=[r.query('mode==@m and method==@key and task==@t and step==0').distance.values for t in [30,60,100]]
   pos=np.arange(3)+off
   a.boxplot(data,positions=pos,widths=.27,whis=(10,90),showfliers=False,patch_artist=True,boxprops=dict(facecolor=c+'D8',edgecolor=c),medianprops=dict(color='white'),whiskerprops=dict(color=c),capprops=dict(color=c))
   a.scatter(pos,[np.mean(b) for b in data],marker='D',color='gold',ec='#222',s=29,zorder=6);a.plot([],[],color=c,lw=6,label=l)
  a.set(ylabel='Absolute distance\nerror (mm)')
 a.set_xticks(range(3),z.task);a.set_xlabel('Distance (m)')
done(5)
start(['All wells, 100 m target','Later wells, 100 m target','All wells, third station','Later wells, third station'])
for j,a in enumerate(ax):
 m='later' if j%2 else 'whole';t=100 if j<2 else 3
 z=r.query("mode==@m and task==@t").groupby(['step','method']).endpoint.mean().unstack()
 for key,c,l,mark in [('tangent',blue,'Tangent','o'),('raw',green,'Forecast','s')]:
  b=r.query("mode==@m and task==@t and method==@key").groupby('step').endpoint
  xx=z.index.to_numpy()+(-.065 if key=='tangent' else .065)
  a.vlines(xx,b.quantile(.1),b.quantile(.9),color=c,lw=1.6)
  a.vlines(xx,b.quantile(.25),b.quantile(.75),color=c,lw=8,alpha=1)
  line(a,xx,z[key],c,mark,l)
 for i in z.index:a.text(i,.915,f'{z.tangent[i]-z.raw[i]:.1f}',ha='center',transform=a.get_xaxis_transform(),fontsize=9,color='#263947')
 a.margins(x=.09,y=.14)
 a.set_xticks(z.index);a.set(xlabel='New surveys received',ylabel='Endpoint error (mm)')
done(6)
start(['All wells, 100 m','Later wells, 100 m','Well W08','Well W04'])
for j,a in enumerate(ax[:2]):
 z=w.query("source=='archive' and task==100 and mode==@m") if False else w[(w.source=='archive')&(w.task==100)&(w['mode']==('later' if j else 'whole'))]
 y=np.arange(len(z));a.axvline(0,color=gray,lw=.8)
 for vals,c,off,mark,label in [(z.tan-z.point,green,-.14,'o','Endpoint'),(z.td-z.dist,orange,.14,'s','Distance')]:
  a.hlines(y+off,0,vals,color=c,lw=1.1);a.scatter(vals,y+off,color=c,marker=mark,s=14,label=label)
 a.set_yticks(y,[lab[k] for k in z.well],fontsize=7);a.invert_yaxis();a.set_xlabel('Error reduction (mm)')
path(ax[2],'W08');path(ax[3],'W04')
done(7)
start(['All wells, 60 m','Later wells, 60 m','All wells, 100 m','Later wells, 100 m'])
for j,a in enumerate(ax):
 v=pd.read_csv('geometry_controls_pairs.csv')
 v=v[(v['mode']==('later' if j%2 else 'whole'))&(v.task==(100 if j>=2 else 60))]
 for i,(k,c) in enumerate(zip(['tan','last_curvature','linear','point','constant_acceleration'],[gray,red,blue,green,orange])):
  x=v[k].values
  a.scatter(x,np.full(len(x),i)+np.random.default_rng(112).uniform(-.21,.21,len(x)),s=4,color=c,alpha=.85,edgecolors='none')
  a.plot(np.percentile(x,[10,90]),[i,i],color='#191919',lw=1.2)
  a.plot(np.percentile(x,[25,75]),[i,i],color='#191919',lw=3.2)
  a.scatter(x.mean(),i,marker='D',color='gold',edgecolor='#191919',s=32,zorder=5)
 a.set_xscale('log');a.set_yticks(range(5),['Tangent','Last bend','Linear','Piecewise','Quadratic'],fontsize=8);a.invert_yaxis();a.set_xlabel('Endpoint error (mm)')
fig.subplots_adjust(left=.13,wspace=.405)
done('S1',False)
reg=pd.read_csv(folder/'region_summary.csv')
start(['All wells, coverage','Later wells, coverage','All wells, area','Later wells, area'])
for j,a in enumerate(ax):
 for k,sh,c,m,l in [('tangent','circle',blue,'o','Tangent circle'),('raw','circle',green,'s','Forecast circle'),('raw','ellipse',orange,'^','Forecast ellipse')]:
  z=sub(reg[(reg.level==.9)&(reg.method==k)&(reg['shape']==sh)],'later' if j%2 else 'whole')
  line(a,range(3),z.coverage*100 if j<2 else z.area,c,m,l)
  if j<2 and l=='Forecast circle':
   for i,b in enumerate(z.itertuples()):a.text(i,.92,'n = '+str(int(b.n)),transform=a.get_xaxis_transform(),ha='center',fontsize=8)
  a.margins(x=.13,y=.23)
 if j<2:a.axhline(90,color=gray,ls='--',lw=1)
 a.set_xticks(range(3),z.task);a.set(xlabel='Distance (m)',ylabel='Coverage (%)' if j<2 else 'Mean area (m²)')
done('S2')


start(['Eastward displacement','Northward displacement','Drift distance','Direction error'])
fig.subplots_adjust(right=.87,left=.095,bottom=.10,hspace=.335,wspace=.30)
z=r.query("mode=='whole' and task==100 and step==0").sort_values(['well','start'])
u=z.query("method=='raw'")
assert len(u)==633
he=[]
for a,x,y in zip(ax,[u.obsE,u.obsN,np.hypot(u.obsE,u.obsN)],[u.E,u.N,np.hypot(u.E,u.N)]):
 x=x/1000;y=y/1000
 l=min(x.min(),y.min());h=max(x.max(),y.max());pad=(h-l)*.045
 l=l-pad if l<0 else 0;h+=pad
 he.append(a.hexbin(x,y,gridsize=34,mincnt=1,cmap='viridis',extent=(l,h,l,h),linewidths=.17))
 counts,edges=np.histogram(x,bins=32,range=(l,h))
 a.stairs(l-(h-l)*.14+(h-l)*.11*counts/counts.max(),edges,baseline=l-(h-l)*.14,fill=True,alpha=.9,color=blue)
 counts,edges=np.histogram(y,bins=32,range=(l,h))
 a.stairs(h+(h-l)*.14-(h-l)*.11*counts/counts.max(),edges,baseline=h+(h-l)*.14,orientation='horizontal',fill=True,alpha=.9,color=green)
 a.plot([l,h],[l,h],'--',lw=1,color='#303439')
 a.set(xlim=(l,h+.14*(h-l)),ylim=(l-.14*(h-l),h),xlabel='Reference (m)',ylabel='Predicted (m)')
 a.text(.04,.94,f'MAE = {abs(x-y).mean()*1000:.0f} mm',transform=a.transAxes,va='top',fontsize=8.5)
 a.xaxis.set_major_locator(MaxNLocator(5));a.yaxis.set_major_locator(MaxNLocator(5))
v=max(i.get_array().max() for i in he)
for i in he:i.set_norm(mpl.colors.LogNorm(1,v))
cb=fig.colorbar(he[0],cax=fig.add_axes([.89,.22,.018,.56]),ticks=[i for i in [1,2,5,10,20,50,100] if i<=v],format='%d')
cb.set_label('Forecasts per hexagon')
p90=[]
for m,c,ls,name in [('tangent',blue,'--','Tangent'),('raw',green,'-','Forecast')]:
 b=z[z.method==m]
 assert (np.hypot(b.E,b.N)*np.hypot(b.obsE,b.obsN)>0).all()
 err=np.degrees(abs(np.arctan2(b.E*b.obsN-b.N*b.obsE,b.E*b.obsE+b.N*b.obsN)))
 p90.append(np.percentile(err,90))
 ax[3].step(np.sort(err),100*np.arange(1,len(b)+1)/len(b),where='post',ls=ls,color=c,label=name)
ax[3].set(xlabel='Absolute bearing error (°)',ylabel='Cumulative share (%)',xlim=(0,180),ylim=(0,101),xticks=[0,45,90,135,180])
ax[3].scatter(np.percentile(err,[50,90]),[50,90],marker='o',s=24,edgecolor='white',color=c,zorder=6)
ax[3].axhline(90,ls=':',lw=.8,color=gray)
ax[3].text(78,65,f'90th percentile\nTangent   {p90[0]:.1f}°\nForecast  {p90[1]:.1f}°',fontsize=8.5)
ax[3].legend(loc='lower right',frameon=False,fontsize=9)
done(3,False)
