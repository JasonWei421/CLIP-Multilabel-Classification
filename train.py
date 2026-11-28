import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from models import Simple_classifier, dropoutmlp, dropoutCNN
from metrics import multilabel_f1

def main():
    p=argparse.ArgumentParser();p.add_argument('--features',type=Path);p.add_argument('--synthetic',action='store_true');p.add_argument('--epochs',type=int,default=20);p.add_argument('--seed',type=int,default=42);p.add_argument('--model',choices=['mlp','dropout-mlp','cnn'],default='mlp');p.add_argument('--metric',choices=['macro_f1','micro_f1'],default='macro_f1');p.add_argument('--output',type=Path,default=Path('outputs/best.pt'));a=p.parse_args()
    if a.epochs<1:p.error('epochs must be positive')
    torch.manual_seed(a.seed);torch.set_num_threads(2);rng=np.random.default_rng(a.seed)
    if a.synthetic:
        x=rng.normal(size=(96,1024)).astype('float32');y=(x[:,:18]>.6).astype('float32')
    elif a.features:
        with np.load(a.features,allow_pickle=False) as data:
            x=np.concatenate([data['text_features'],data['image_features']],axis=1).astype('float32');y=data['labels'].astype('float32')
    else:p.error('Provide --features or --synthetic')
    if x.ndim!=2 or x.shape[1]!=1024 or y.shape!=(len(x),18) or len(x)<10 or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():p.error('Expected finite [N,1024] features and binary [N,18] labels, N>=10')
    idx=rng.permutation(len(x));cut=int(len(x)*.8);tr,va=idx[:cut],idx[cut:]
    net={'mlp':Simple_classifier,'dropout-mlp':dropoutmlp,'cnn':dropoutCNN}[a.model]();opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    loader=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(y[tr])),batch_size=32,shuffle=True)
    best=-1.;state=None;history=[];stale=0
    for epoch in range(a.epochs):
        net.train()
        for xb,yb in loader:
            opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy(net(xb),yb);loss.backward();opt.step()
        net.eval()
        with torch.no_grad(): metrics=multilabel_f1(net(torch.from_numpy(x[va])).numpy(),y[va])
        history.append({'epoch':epoch+1,**metrics})
        if metrics[a.metric]>best:
            best=metrics[a.metric];state=copy.deepcopy(net.state_dict());stale=0
        else:stale+=1
        if stale>=5:break
    net.load_state_dict(state);a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':state,'model':a.model,'selection_metric':a.metric,'seed':a.seed},a.output)
    report={'synthetic':a.synthetic,'selection_metric':a.metric,'best_validation_score':best,'history':history,'split_seed':a.seed,'train_samples':len(tr),'validation_samples':len(va)}
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
