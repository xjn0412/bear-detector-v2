"""Create an isolated fine-tuning run from COCO-format data and detector weights."""
import argparse,json,copy
from pathlib import Path
from common import ROOT,categories,normalize,transfer,weights,config,digest

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
 for n in ['train-json','val-json','train-images','val-images']:p.add_argument('--'+n)
 p.add_argument('--output',required=True)
 p.add_argument('--data',help='YOLO detection dataset YAML; alternative to the four COCO arguments')
 p.add_argument('--strict-labels',action='store_true',help='Fail on invalid images or labels in either split')
 p.add_argument('--missing',choices=['skip','background'],default='skip')
 p.add_argument('--epochs',type=int);p.add_argument('--batch',type=int);p.add_argument('--lr',type=float)
 p.add_argument('--recipe',choices=['auto','transfer','coco','auto25','balanced','augment','legacy','tuned','baseline','cap'],default='legacy')
 p.add_argument('--normalized-splits',action='store_true',help=argparse.SUPPRESS)
 p.add_argument('--world',type=int,default=1)
 p.add_argument('--accumulate',type=int)
 p.add_argument('--multiscale',action=argparse.BooleanOptionalAction,default=None)
 p.add_argument('--backbone-init')
 p.add_argument('--patience',type=int,default=20)
 p.add_argument('--domain',choices=['general','defect'],default='general')
 p.add_argument('--flipud',action='store_true')
 a=p.parse_args()
 if a.world < 1:p.error('world must be positive')
 if a.backbone_init and a.recipe!='coco':p.error('backbone-init requires recipe=coco')
 if (a.epochs is not None and a.epochs<1) or (a.batch is not None and a.batch<1) or (a.lr is not None and a.lr<=0):raise ValueError('Invalid training settings')
 coco_args=[a.train_json,a.val_json,a.train_images,a.val_images]
 if a.data and any(coco_args):p.error('Use --data OR the four COCO arguments')
 if not a.data and not all(coco_args):p.error('Provide --data or all four COCO arguments')
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
 if a.recipe=='coco' and a.data:
  p.error('recipe=coco requires a COCO 2017 directory. Use recipe=transfer for YAML')
 if a.data:
  from yolo_to_coco import convert
  converted=convert(a.data,out/'yolo',a.strict_labels,skip_invalid=not a.strict_labels,missing=a.missing)
  for k in ['train_json','val_json','train_images','val_images']:setattr(a,k,converted[k])
 tr=json.loads(Path(a.train_json).read_text());va=json.loads(Path(a.val_json).read_text());schema=categories(tr)
 occupied=set()
 for name,data,images in [('train',tr,a.train_images),('val',va,a.val_images)]:
  if not a.data and not a.normalized_splits:
   from coco_audit import audit
   data=audit(data,images,schema,name,out,not a.strict_labels,occupied)
  data=normalize(data,schema)
  if name=='train':tr=data
  else:va=data
  if not data['images']:raise ValueError('Empty '+name+' split')
  for im in data['images']:
   if not (Path(images)/im['file_name']).is_file():raise FileNotFoundError(im['file_name'])
  (out/(name+'.json')).write_text(json.dumps(data))
 if {x['file_name'] for x in tr['images']}&{x['file_name'] for x in va['images']} and Path(a.train_images).resolve()==Path(a.val_images).resolve():
  raise ValueError('Train/validation images overlap')
 import yaml,torch
 d=config(a.config).yaml_cfg;d=copy.deepcopy(d)
 kind=d['DEIM']['backbone']
 large=kind=='BearLargeBackbone'
 if a.batch is None:
  ref=128 if a.recipe=='coco' else (8 if large or a.recipe not in ('auto','transfer') else 16)
  a.batch=max(1,min(ref,len(tr['images']))//a.world)*a.world
 if a.recipe!='legacy':
  from transfer_recipe import choose
  plan=choose(tr,d['DEIM']['backbone'],a.batch,a.epochs,a.lr,a.patience,a.recipe,a.domain,a.flipud)
  if plan.get('version')=='2.6':
   # 'batch' is the effective batch after accumulation across all ranks.
   per_rank=a.batch//a.world
   auto_acc=1
   if plan['recipe']=='coco':
    max_micro=8 if large else 16
    auto_acc=next((i for i in range(1,per_rank+1) if not per_rank%i and per_rank//i<=max_micro),1)
   acc=auto_acc if a.accumulate is None else a.accumulate
   if acc<1 or a.batch%(a.world*acc):
    raise ValueError('Global batch must be divisible by GPUs times accumulate')
   plan.update(accumulate=acc,ignore_invalid=not a.strict_labels,missing='skip' if a.strict_labels else a.missing)
   if a.multiscale is not None:plan['multiscale']=a.multiscale
   if plan['copy_paste'] and not any(ann.get('segmentation') for ann in tr['annotations']):
    plan['copy_paste']=0.
  a.epochs=plan['epochs']
  a.lr=plan['rates']['head']
  (out/'recipe.json').write_text(json.dumps(plan,indent=2))
  print('Training recipe',plan,flush=True)
 else:
  if a.flipud or a.domain!='general' or a.patience!=20:
   p.error('domain, flipud and patience overrides need an adaptive recipe')
  a.epochs=a.epochs or 30
  a.lr=a.lr or 1e-4
 d.update(num_classes=len(schema),remap_mscoco_category=False,output_dir=str(out/'training'),epoches=a.epochs,device='cuda')
 for n,images in [('train',a.train_images),('val',a.val_images)]:
  loader=d[n+'_dataloader'];loader['total_batch_size']=a.batch
  loader['dataset'].update(ann_file=str(out/(n+'.json')),img_folder=str(Path(images).resolve()))
 # Legacy loader settings. Adaptive runs use the streaming loader and recipe.json.
 ds=d['train_dataloader']['dataset'];ops=ds['transforms']['ops']
 ds['transforms']={'type':'Compose','ops':[x for x in ops if x['type'] not in ['Mosaic','RandomIoUCrop','RandomZoomOut']]}
 coll=d['train_dataloader']['collate_fn']
 coll.update(mixup_prob=0.,copyblend_prob=0.,stop_epoch=a.epochs,base_size_repeat=None)
 if len(tr['images'])<a.batch:raise ValueError('Batch exceeds training images; reduce --batch')
 d['warmup_iter']=max(1,min(500,(len(tr['images'])//a.batch)*a.epochs//10))
 d['scaler']['init_scale']=1024.0 if d['DEIM']['backbone']=='FourScaleHybrid' else 1.0
 d['optimizer']['lr']=a.lr;d['flat_epoch']=0;d['no_aug_epoch']=min(5,a.epochs//4)
 d['DEIMCriterion']['matcher']['matcher_change_epoch']=a.epochs
 (out/'config.yml').write_text(yaml.safe_dump(d,sort_keys=False))
 torch.manual_seed(42);cfg=config(out/'config.yml');m=cfg.model
 if a.recipe=='coco':
  # Reinitialize neck, decoder, class and denoising weights. Never import detector rows.
  if a.backbone_init:
   ck=torch.load(a.backbone_init,map_location='cpu',weights_only=True)
   src=ck.get('model',ck)
  else:
   src,ck=weights(a.checkpoint)
  bb={k.removeprefix('backbone.'):v for k,v in src.items() if k.startswith('backbone.')}
  m.backbone.load_state_dict(bb or src,strict=True)
  adapted=m.state_dict()
  reset=[k for k in adapted if not k.startswith('backbone.')]
  print('COCO: using backbone only from',a.backbone_init or a.checkpoint,flush=True)
 else:
  src,ck=weights(a.checkpoint);adapted,reset=transfer(m.state_dict(),src)
 m.load_state_dict(adapted,strict=True)
 torch.save({'model':m.state_dict(),'last_epoch':-1},out/'initial.pth')
 mapping={'num_classes':len(schema),'classes':[{'index':i,'category_id':c['id'],'name':c['name']} for i,c in enumerate(schema)]}
 (out/'classes.json').write_text(json.dumps(mapping,indent=2))
 (out/'initialization.json').write_text(json.dumps({'source_checkpoint':str(Path(a.backbone_init or a.checkpoint).resolve()),'source_sha256':digest(a.backbone_init or a.checkpoint),'backbone_only':a.recipe=='coco','reset_parameters':reset,'optimizer_ema_scaler_reset':True,'classes':mapping,'seed':42},indent=2))
 print('Prepared',out,'classes=',len(schema),'Fresh optimizer/EMA/scaler; no prior class rows reused.')
if __name__=='__main__':main()
