import argparse,json
from pathlib import Path
import numpy as np
import torch
from models import Simple_classifier,dropoutmlp,dropoutCNN
from metrics import multilabel_f1
def main():
    p=argparse.ArgumentParser();p.add_argument('--features',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('outputs/predictions.npz'));a=p.parse_args()
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model={'mlp':Simple_classifier,'dropout-mlp':dropoutmlp,'cnn':dropoutCNN}[checkpoint['model']]();model.load_state_dict(checkpoint['state_dict']);model.eval()
    with np.load(a.features,allow_pickle=False) as z:
        x=np.concatenate([z['text_features'],z['image_features']],axis=1).astype('float32');labels=z['labels'] if 'labels' in z else None
    if x.ndim!=2 or x.shape[1]!=1024 or not np.isfinite(x).all():raise ValueError('Expected finite [N,1024] fused features')
    with torch.no_grad():prob=model(torch.from_numpy(x)).numpy()
    a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,probabilities=prob,predictions=(prob>=.5).astype('int8'))
    print(json.dumps({'samples':len(x),'metrics':multilabel_f1(prob,labels) if labels is not None else None}))
if __name__=='__main__':main()
