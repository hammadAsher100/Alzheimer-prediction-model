"""Grouped training-fold DINOv2 partial fine-tune pilot, one CPU job."""
import csv,json
from pathlib import Path
import numpy as np, torch, timm
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import Dataset,DataLoader
from common.preprocess import preprocess_pil
import config
OUT=Path('outputs/experiments/dinov2_finetune');OUT.mkdir(parents=True,exist_ok=True)
rows=[r for r in csv.DictReader(open('data/splits.csv',encoding='utf-8-sig')) if r['split']=='train']
y=np.array([int(r['class_idx']) for r in rows]); groups=np.array([r['group_id'] for r in rows])
cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
tr,va=next(cv.split(np.zeros(len(y)),y,groups));print('fold',len(tr),len(va),flush=True)
class DS(Dataset):
 def __init__(self,ix):self.ix=ix
 def __len__(self):return len(self.ix)
 def __getitem__(self,j):
  i=self.ix[j]
  with Image.open(rows[i]['filepath']) as im: x=preprocess_pil(im.convert('L').convert('RGB'),224)
  return x,int(y[i])
torch.set_num_threads(6);torch.manual_seed(42)
m=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=True,img_size=224,num_classes=4)
for p in m.parameters():p.requires_grad=False
for b in m.blocks[-2:]:
 for p in b.parameters():p.requires_grad=True
for p in m.norm.parameters():p.requires_grad=True
for p in m.head.parameters():p.requires_grad=True
opt=torch.optim.AdamW([{'params':[p for b in m.blocks[-2:] for p in b.parameters()],'lr':1e-5},{'params':list(m.norm.parameters()),'lr':1e-5},{'params':list(m.head.parameters()),'lr':2e-4}],weight_decay=.05)
counts=np.bincount(y[tr],minlength=4); weights=torch.tensor(len(tr)/(4*np.maximum(counts,1)),dtype=torch.float32)
loader=DataLoader(DS(tr),batch_size=12,shuffle=True,num_workers=0)
m.train(); losses=[]
for step,(x,t) in enumerate(loader):
 opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(m(x),t,weight=weights);loss.backward();opt.step();losses.append(loss.item())
 if step%50==0:print('step',step,'loss',round(loss.item(),4),flush=True)
m.eval();pred=[]
with torch.no_grad():
 for x,t in DataLoader(DS(va),batch_size=12):pred.extend(m(x).argmax(1).tolist())
pred=np.array(pred);metrics={'fold':0,'n_train':len(tr),'n_val':len(va),'accuracy':accuracy_score(y[va],pred),'macro_f1':f1_score(y[va],pred,average='macro'),'confusion':confusion_matrix(y[va],pred,labels=range(4)).tolist(),'loss':float(np.mean(losses))}
json.dump(metrics,open(OUT/'dinov2_small_last2_fold0.json','w'),indent=2);torch.save(m.state_dict(),OUT/'dinov2_small_last2_fold0.pt');print(metrics,flush=True)
