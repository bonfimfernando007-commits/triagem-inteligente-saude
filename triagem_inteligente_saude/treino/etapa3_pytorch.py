"""PyTorch: CNN comparável à de TensorFlow; salvamento confiável por caminho absoluto."""
import time
import numpy as np
from util import SALVOS,preparar,guardar_json,semente
from dados.imagens import carregar
from modelos.cnn_torch import CNNTorch
from avaliacao.avancada import binario

def executar(epocas=5):
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset,DataLoader
    preparar();semente();torch.manual_seed(42)
    (xt,yt),(xv,yv),(xe,ye)=carregar()
    def loader(x,y,embaralhar=False):
        tens=torch.from_numpy(np.transpose(x,(0,3,1,2)).copy())
        labels=torch.from_numpy(y.astype('float32').copy())
        return DataLoader(TensorDataset(tens,labels),batch_size=64,shuffle=embaralhar,num_workers=0)
    treino=loader(xt,yt,True);valid=loader(xv,yv);teste=loader(xe,ye)
    modelo=CNNTorch();otim=torch.optim.Adam(modelo.parameters(),lr=.001);crit=nn.BCEWithLogitsLoss()
    inicio=time.perf_counter();historico={'accuracy':[],'val_accuracy':[],'loss':[],'val_loss':[]}
    for epoca in range(epocas):
        modelo.train();corretos=0;total=0;perda=0
        for x,y in treino:
            otim.zero_grad();logits=modelo(x);l=crit(logits,y);l.backward();otim.step()
            corretos+=int(((logits.detach()>0).int()==y.int()).sum());total+=len(y);perda+=float(l.detach())*len(y)
        modelo.eval();ac_val=0;tot_val=0;loss_val=0
        with torch.no_grad():
            for x,y in valid:
                logits=modelo(x);ac_val+=int(((logits>0).int()==y.int()).sum());tot_val+=len(y);loss_val+=float(crit(logits,y))*len(y)
        historico['accuracy'].append(corretos/total);historico['val_accuracy'].append(ac_val/tot_val)
        historico['loss'].append(perda/total);historico['val_loss'].append(loss_val/tot_val)
        print(f'Época {epoca+1}/{epocas}: treino {corretos/total:.2%}, validação {ac_val/tot_val:.2%}')
    pred=[]
    with torch.no_grad():
        for x,_ in teste:pred.extend(torch.sigmoid(modelo(x)).numpy().tolist())
    res=binario(ye,np.array(pred));res.update({'segundos':round(time.perf_counter()-inicio,2),'parametros':sum(p.numel() for p in modelo.parameters())})
    # .pt com pesos é a exportação principal; evita o torch.jit.trace problemático em Python 3.14.
    arquivo=SALVOS/'cnn_pneumoniamnist_torch.pt'
    SALVOS.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':modelo.state_dict(),'arquitetura':'CNNTorch','entrada':[1,28,28],'semente':42},arquivo)
    if not arquivo.is_file():raise RuntimeError(f'Exportação não encontrada: {arquivo}')
    from avaliacao.avancada import plot_hist,plot_roc
    plot_hist(historico,'pytorch');plot_roc(ye,pred,'pytorch')
    guardar_json('resultados_etapa3_pytorch.json',{'framework':'PyTorch','metricas':res,'arquivo_modelo':str(arquivo),'aviso':'Uso acadêmico; não é diagnóstico.'})
    print('PyTorch concluído. Pesos salvos:',arquivo)
    return res
if __name__=='__main__':executar()
