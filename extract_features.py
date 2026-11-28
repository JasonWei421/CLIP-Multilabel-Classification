"""Optional CLIP encoding. Downloading pretrained weights happens only when invoked."""
import argparse,csv
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,required=True);p.add_argument('--image-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import clip,torch
    from PIL import Image
    model,preprocess=clip.load('ViT-B/32',device='cpu');model.eval();images=[];texts=[];labels=[]
    with a.csv.open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            # CSV schema: image, text, labels. Labels are space-separated class IDs in [0,17].
            path=(a.image_root/row['image']).resolve()
            if a.image_root.resolve() not in path.parents:raise ValueError('Image path escapes image root')
            with Image.open(path) as im:image=preprocess(im.convert('RGB')).unsqueeze(0)
            with torch.no_grad():
                images.append(model.encode_image(image).float().numpy()[0]);texts.append(model.encode_text(clip.tokenize([row['text']],truncate=True)).float().numpy()[0])
            target=np.zeros(18,dtype='float32')
            for label in row['labels'].split():
                index=int(label)
                if index<0 or index>=18:raise ValueError('Class ID outside [0,17]')
                target[index]=1
            labels.append(target)
    if not images:raise ValueError('No samples')
    a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,image_features=np.asarray(images),text_features=np.asarray(texts),labels=np.asarray(labels));print('Encoded',len(images),'samples')
if __name__=='__main__':main()
