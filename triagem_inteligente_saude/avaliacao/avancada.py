"""Métricas e figuras de treino e avaliação."""
import numpy as np
from util import preparar,GRAFICOS

def binario(y,p,limiar=.5):
    from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_fscore_support, accuracy_score, roc_curve
    pred=(np.asarray(p).reshape(-1)>=limiar).astype(int)
    y=np.asarray(y).reshape(-1)
    m=confusion_matrix(y,pred,labels=[0,1]); pr,re,f,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    return {'acuracia':float(accuracy_score(y,pred)),'recall_pneumonia':float(re[1]),'precisao_classes':pr.tolist(),'recall_classes':re.tolist(),'f1_classes':f.tolist(),'f1_macro':float(np.mean(f)),'auc':auc,'matriz_confusao':m.tolist(),'limiar':limiar}

def plot_hist(h,nome):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    preparar()
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for eixo,ch in zip(axs,('loss','accuracy')):
        for campo in (ch,'val_'+ch):
            if campo in h: eixo.plot(h[campo],label=campo)
        eixo.set(xlabel='Época',title=ch);eixo.legend();eixo.grid(alpha=.2)
    fig.tight_layout();fig.savefig(GRAFICOS/f'{nome}_curvas.png',dpi=140);plt.close(fig)

def plot_roc(y,p,nome):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve,roc_auc_score
    if len(np.unique(y))<2:return
    fpr,tpr,_=roc_curve(y,p)
    fig,ax=plt.subplots();ax.plot(fpr,tpr,label=f'AUC={roc_auc_score(y,p):.3f}');ax.plot([0,1],[0,1],'--');ax.legend();ax.set(xlabel='1 - especificidade',ylabel='Recall',title='Curva ROC');fig.savefig(GRAFICOS/f'{nome}_roc.png',dpi=140);plt.close(fig)
