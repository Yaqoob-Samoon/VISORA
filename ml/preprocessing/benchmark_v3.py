"""VISORA V3 development benchmark. Run from the VISORA root with --check or --run."""
import argparse, hashlib, io, json, os, platform, resource, time
from pathlib import Path
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score

BASE = Path.cwd()
DATA = BASE / 'data'
OUT = BASE / 'artifacts/embeddings/v3_benchmark'
REPORT = BASE / 'artifacts/metrics/v3_benchmark'
K, TRAIN, VAL, SEED = 365, 200, 50, 42
MODELS = {'b16': ('openai/clip-vit-base-patch16',512),
          'dino': ('facebook/dinov2-base',768),
          'l14': ('openai/clip-vit-large-patch14',768)}
FOLDER = DATA/'processed/consolidated_final'
def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, path)

def sample():
    y = np.load(FOLDER/'labels.npy', mmap_mode='r')
    require(len(y)==1780091 and y.min()==0 and y.max()==K-1, 'Unexpected final labels')
    rng = np.random.default_rng(SEED)
    ids, roles = [], []
    used = np.zeros(len(y),dtype=bool)
    for role, count, expected in [('train',TRAIN,1424072),('val',VAL,178009)]:
        idx = np.load(DATA/'splits/final'/f'{role}_idx.npy')
        require(len(idx)==expected and idx.min()>=0 and idx.max()<len(y) and
                not used[idx].any() and len(np.unique(idx))==len(idx), 'Invalid or overlapping split')
        used[idx] = True
        order = idx[np.argsort(y[idx],kind='stable')]
        bins = np.bincount(y[idx],minlength=K)
        require(bins.min()>=count, 'Insufficient class support')
        for group in np.split(order,bins.cumsum()[:-1]):
            ids.extend(rng.choice(group,count,replace=False))
            roles.extend([role=='train']*count)
    ids = np.asarray(ids)
    with np.load(DATA/'processed/clean_manifest_final.npz',allow_pickle=False) as m:
        require(np.array_equal(y[ids],m['labels'][ids]),'Manifest labels differ')
        shards, rows, hashes = [m[key][ids] for key in ('shard_ids','row_ids','hashes')]
    require(len(np.unique(hashes))==len(ids),'Duplicate images in sample')
    require(len(np.unique(shards.astype('int64')*1000000+rows))==len(ids),'Repeated source rows')
    p = np.lexsort((rows,shards))
    items = [x[p] for x in (ids,np.array(roles),shards,rows,hashes,y[ids])]
    key = hashlib.sha256(b''.join(x.tobytes() for x in items)).hexdigest()
    folder = OUT/key[:16]
    folder.mkdir(parents=True,exist_ok=True)
    np.savez(folder/'sample.npz',indices=items[0],training=items[1],shards=items[2],
             rows=items[3],hashes=items[4],labels=items[5])
    print(f'Sample {key[:16]} | {TRAIN*K:,} training | {VAL*K:,} validation | {K} classes')
    return items,key,folder

def images(shard, rows, hashes):
    path = DATA/'raw/places365/data'/f'train-{int(shard):05d}-of-00039.parquet'
    table = pq.ParquetFile(path)
    cursor = 0
    for batch in table.iter_batches(batch_size=512,columns=['image']):
        end = cursor + batch.num_rows
        lo,hi = np.searchsorted(rows,[cursor,end])
        for i in range(lo,hi):
            raw = batch.column(0)[int(rows[i])-cursor].as_py()['bytes']
            with Image.open(io.BytesIO(raw)) as src:
                im = src.convert('RGB')
            require(hashlib.sha256(im.tobytes()).hexdigest().encode()==hashes[i],
                    f'Image hash differs at shard {shard} row {rows[i]}')
            yield im
        cursor = end
        if hi==len(rows):
            return
    raise RuntimeError('Missing image rows')

def validate(x,n,d):
    require(x.shape==(n,d) and x.dtype==np.float32 and np.isfinite(x).all()
            and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4),'Invalid embeddings')

def score(x,y,training):
    # Fixed ridge regression against one-hot labels. Scores are not probabilities.
    model = Ridge(alpha=1.0,solver='cholesky',fit_intercept=True)
    model.fit(x[training],np.eye(K,dtype=np.float32)[y[training]])
    z = model.predict(x[~training])
    require(np.isfinite(z).all(),'Invalid scores')
    target = y[~training]
    pred = z.argmax(1)
    top5 = np.argpartition(z,-5,axis=1)[:,-5:]
    return dict(top1=float((pred==target).mean()),
                top5=float((top5==target[:,None]).any(1).mean()),
                macro_f1=float(f1_score(target,pred,average='macro',zero_division=0)))

def encoder(name,items,key,folder,batchsize,smoke):
    import torch
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPImageProcessor
    from huggingface_hub import HfApi
    repo,dim = MODELS[name]
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    dest = folder/name
    dest.mkdir(exist_ok=True)
    meta = dest/'encoder.json'
    if meta.exists():
        config=json.loads(meta.read_text())
        require(config['repo']==repo and config['sample']==key,'Cache mismatch')
    else:
        config=dict(repo=repo,sample=key,revision=HfApi().model_info(repo).sha)
        save(meta,config)
    rev = config['revision']
    print(f'{name} | {repo} | {device} | {rev}',flush=True)
    dino = name=='dino'
    processor=(AutoImageProcessor if dino else CLIPImageProcessor).from_pretrained(repo,revision=rev)
    model=(AutoModel if dino else CLIPModel).from_pretrained(repo,revision=rev).eval().to(device)
    @torch.inference_mode()
    def embed(ims):
        pixels=processor(images=ims,return_tensors='pt')['pixel_values'].to(device)
        if dino:
            z=model(pixel_values=pixels).last_hidden_state[:,0,:]
        else:
            z=model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
        return torch.nn.functional.normalize(z.float(),dim=1).cpu().numpy()
    _,_,shards,rows,hashes,_ = items
    parts = []
    for shard in np.unique(shards):
        pos=np.flatnonzero(shards==shard)
        if smoke:
            pos=pos[:8]
        path=dest/f'{shard:02d}.npz'
        if path.exists() and not smoke:
            with np.load(path) as p:
                x=p['features']
                elapsed=float(p['seconds'])
                require(str(p['revision'])==rev and str(p['sample'])==key,'Cache identity mismatch')
            validate(x,len(pos),dim)
        else:
            t=time.perf_counter()
            blocks,buf=[],[]
            for im in images(shard,rows[pos],hashes[pos]):
                buf.append(im)
                if len(buf)==batchsize:
                    blocks.append(embed(buf))
                    buf=[]
            if buf:
                blocks.append(embed(buf))
            x=np.concatenate(blocks)
            elapsed=time.perf_counter()-t
            validate(x,len(pos),dim)
            if smoke:
                print('PASS',name,'image hashes and encoder output',x.shape)
                return
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f,features=x,seconds=elapsed,revision=rev,sample=key)
            os.replace(tmp,path)
        print(f'{name} shard {shard+1}/39 | {len(pos)} images | {len(pos)/elapsed:.1f} images/s',flush=True)
        parts.append((x,elapsed))
    features=np.concatenate([x for x,_ in parts])
    sec=sum(t for _,t in parts)
    return features,dict(config,images_per_sec=len(features)/sec,extraction_seconds=sec,device=device)

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--run',action='store_true')
    parser.add_argument('--models',nargs='+',choices=list(MODELS),default=['b16','dino'])
    parser.add_argument('--batch',type=int,default=16)
    args=parser.parse_args()
    require(args.batch>0,'Batch size must be positive')
    items,key,folder=sample()
    ids,train,shards,rows,hashes,y=items
    dest=REPORT/key[:16]
    dest.mkdir(parents=True,exist_ok=True)
    for name in ['b32']+args.models:
        if name=='b32':
            x=np.load(FOLDER/'features.npy',mmap_mode='r')[ids]
            validate(x,len(ids),512)
            info=dict(repo='openai/clip-vit-base-patch32',sample=key,source='cached V1 features')
        else:
            result=encoder(name,items,key,folder,args.batch,args.check)
            if args.check:
                continue
            x,info=result
            del result
        scores=score(x,y,train)
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        info.update(scores,probe='ridge one-hot alpha=1',seed=SEED,training=int(train.sum()),
                    validation=int((~train).sum()),embedding_bytes=x.nbytes,
                    process_peak_RSS_MiB=rss/(1024**2 if platform.system()=='Darwin' else 1024))
        save(dest/f'{name}.json',info)
        print(f"{name} | top1 {scores['top1']:.3%} | top5 {scores['top5']:.3%} | macro F1 {scores['macro_f1']:.5f}",flush=True)
        del x
    print('CHECK PASSED' if args.check else 'BENCHMARK COMPLETE',dest)

if __name__=='__main__':
    main()
