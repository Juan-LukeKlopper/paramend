#!/usr/bin/env python3
"""Independent original image-to-loss derivatives for the shared encoder scale.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt); Pillow is used as an external image dependency (MIT-CMU; see
LICENSES/Pillow-MIT-CMU.txt). Changes: fixture/harness with explicit verified inputs and
exclusive outputs; upstream arithmetic follows the pinned reference.

Uses the pinned reconstruction, original pretrained weights, publisher labels, and the native
diagnostic's exact proposal geometry. The discrete proposals do not receive gradients. This
verifies one selected encoder parameter, not the complete encoder backward graph. All supplied
inputs are SHA-256 verified before parse/import/load; no network access is performed.
"""
import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    ARCHIVE_SHA256,
    load_verified_reference,
    require_absent,
    sha256_file,
    verify_archive,
    verify_checkpoint,
    verify_input_file,
    write_exclusive_json,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference_compact_probe import semantic_tokenizer  # noqa: E402


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','sample','reference','native','output'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--config-sha256',required=True)
    p.add_argument('--manifest-sha256',required=True)
    p.add_argument('--metadata-sha256',required=True)
    p.add_argument('--native-sha256',required=True)
    p.add_argument('--native-tensors-sha256',required=True)
    p.add_argument('--rgb-decoder',help='Native decoder for a hash-bound equal-RGB derivative comparison')
    p.add_argument('--rgb-decoder-sha256')
    a=p.parse_args()
    out=require_absent(a.output,'--output')
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_input_file('--config',a.config,a.config_sha256)
    verify_input_file('--native',a.native,a.native_sha256)
    verify_input_file('--native-tensors',str(pathlib.Path(a.native).with_suffix('.safetensors')),a.native_tensors_sha256)
    if a.rgb_decoder:
        if not a.rgb_decoder_sha256:
            raise SystemExit('--rgb-decoder requires --rgb-decoder-sha256')
        verify_input_file('--rgb-decoder',a.rgb_decoder,a.rgb_decoder_sha256)
    c=json.loads(pathlib.Path(a.config).read_text())
    verify_input_file('--manifest',c['manifest'],a.manifest_sha256)
    manifest=json.loads(pathlib.Path(c['manifest']).read_text())
    sample=next(s for s in manifest['records'] if s['id']==a.sample)
    meta_path=pathlib.Path(c['cache'])/(a.sample+'.json')
    verify_input_file('--metadata',str(meta_path),a.metadata_sha256)
    verify_checkpoint(c['model'])
    if c.get('cq_learning'):
        verify_archive(c['archive'])
    image_path=pathlib.Path(sample['image'])
    if sample.get('image_sha256') and sha256_file(image_path)!=sample['image_sha256']:
        raise SystemExit('sample image hash differs from the manifest')
    r=load_verified_reference(a.reference,'mirage_reference')
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    meta=json.loads(meta_path.read_text())
    m=r.Mirage(c['model']);leaves={}
    for selected in c['parameters']:
        name=selected['name'];layer=selected.get('layer');initial=m.p[name]
        if layer is None:
            leaves[name]=initial.detach().requires_grad_(True);m.p[name]=leaves[name]
        else:
            assert name.startswith('stack/') and initial.shape[0]==8 and 0<=layer<8,'invalid original layer selection'
            logical=name+'@'+str(layer);leaf=initial[layer].detach().requires_grad_(True);leaves[logical]=leaf
            m.p[name]=torch.cat([initial[:layer],leaf.unsqueeze(0),initial[layer+1:]],dim=0)
    cq_forward=None
    if c.get('cq_learning'):
        key='top_11/self_attn/k_proj/kernel';arc=r.Archive(c['archive']);quantizer=r.Quantizer(arc.codebook,'cpu')
        assert key in leaves and arc.entries[708].shape==(32,512)
        mode=c['cq_learning'];native_meta=json.loads(pathlib.Path(a.native).read_text())
        if mode=='compact_init':
            leaves[key]=torch.tensor(arc.array(708).astype(np.float32).T.copy()).requires_grad_(True)
            m.p[key]=leaves[key]
        elif mode=='exact_forward':
            master=leaves[key];q=quantizer.quantize_rows(master.T,2).T
            m.p[key]=q.detach()+(master-master.detach())
            payload=r.cq_blob_from_latent(master.T.detach(),2,quantizer)
            assert payload.hex()==native_meta['cq_training']['payload_hex'],'independent CQ forward bytes differ'
        else:
            assert mode=='scale_only'
            codes,scales,rows,cols,padded=arc.cq_parts(arc.entries[708])
            leaves[key]=torch.tensor(scales.astype(np.float32).reshape(-1)).log().requires_grad_(True)
            continuous=leaves[key].exp().reshape(32,4,1)
            cb=quantizer.cb[2][torch.tensor(codes.astype(np.int64))]
            q=((cb*continuous.half().float())@quantizer.H).reshape(32,512).T
            surrogate=((cb*continuous)@quantizer.H).reshape(32,512).T
            m.p[key]=q.detach()+(surrogate-surrogate.detach())
            original_codes=arc.raw(708)[:4096]
            payload=original_codes+continuous.detach().half().numpy().reshape(-1).tobytes()
            assert payload.hex()==native_meta['cq_training']['payload_hex'],'independent scale forward bytes differ'
        cq_forward=dict(policy=mode,scope='independent pinned stock quantizer and explicit declared surrogate; other groups FP32')
    rgb=Image.open(sample['image']).convert('RGB');rgb_identity=None
    if a.rgb_decoder:
        import subprocess
        raw=pathlib.Path(a.output).with_name(pathlib.Path(a.output).stem+'-input.rgb');assert not raw.exists()
        subprocess.run([a.rgb_decoder,sample['image'],str(raw)],check=True)
        rgb=Image.frombytes('RGB',tuple(sample['size']),raw.read_bytes())
        rgb_identity=dict(decoder_sha256=hashlib.sha256(pathlib.Path(a.rgb_decoder).read_bytes()).hexdigest(),rgb_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
        assert rgb_identity['rgb_sha256']==sample['rgb_sha256']
    enc=r.Mirage.encode.__wrapped__(m,rgb)
    assert enc['meta']['w']==meta['w'] and enc['meta']['h']==meta['h']
    if c['task']=='semantic':
        vocab=r.vocab_of(r.Archive(c['archive']));sp=semantic_tokenizer(vocab)
        def proposals(key):
            if c.get('supplied_semantic_region',False):
                if key=='texts':return []
                b=meta['box_canvas'];return [dict(box=b,cell=[min(63,int((b[1]+b[3])/2*64)),min(63,int((b[0]+b[2])/2*64))])]
            return [dict(box=x['bbox'],cell=x['cell']) for x in meta[key]]
        memory,valid,refs=r.Mirage.memory.__wrapped__(m,enc,proposals('objects'),proposals('texts'),vocab)
        field=manifest['fields'][0];prefix=[vocab.bos,vocab.lang_ids['en']]+sp.encode('? '+field['name']+'='+'|'.join(field['choices'])+'\n'+field['name']+'=')
        answer=sp.encode(sample['answer'])+[vocab.eos];tokens=prefix+answer
        logits=r.decoder_forward(m,memory,valid,torch.tensor(tokens[:-1]))
        allowed=torch.ones(8299,dtype=torch.bool);allowed[list(vocab.lang_ids.values())]=False;allowed[8203:]=False;allowed[refs]=True
        loss=torch.nn.functional.cross_entropy(logits[len(prefix)-1:].masked_fill(~allowed[None],-float('inf')),torch.tensor(answer))
    elif c['task'] in ('detection','text'):
        assert manifest['schema_version']==2 and not any(sample['known_negatives']),'explicit scope required'
        if c['task']=='text': assert sample['text_state']=='complete','complete text scope required'
        assignments={}
        for instance in sample['texts'] if c['task']=='text' else sample['instances']:
            if instance['crowd'] or instance['ignored']:continue
            box=np.array(instance['bbox'],np.float32)
            box[::2]=box[::2]*np.float32(meta['w'])/np.float32(sample['size'][0])/np.float32(512)
            box[1::2]=box[1::2]*np.float32(meta['h'])/np.float32(sample['size'][1])/np.float32(512)
            if c['task']=='text':
                # Retained text Frame.forward uses FP64 coordinate mapping,
                # unlike historical scoped object targets. Cast only at end.
                box=np.array(instance['bbox'],np.float64)
                box[::2]=(box[::2]*(float(meta['w'])/sample['size'][0])/512.).astype(np.float32)
                box[1::2]=(box[1::2]*(float(meta['h'])/sample['size'][1])/512.).astype(np.float32)
                box=box.astype(np.float32)
            center=(box[:2]+box[2:])*np.float32(32);size=(box[2:]-box[:2])*np.float32(64)
            row=min(int(np.ceil(meta['h']/8))-1,max(0,int(np.floor(center[1]))));col=min(int(np.ceil(meta['w']/8))-1,max(0,int(np.floor(center[0]))))
            dist=float((center[0]-np.float32(col+.5))**2+(center[1]-np.float32(row+.5))**2)
            if (row,col) not in assignments or dist<assignments[row,col][0]:assignments[row,col]=(dist,size,center-np.array([col,row],np.float32))
        raw=torch.einsum('bchw,cd->bhwd',enc['D'],m.p['dense/out/kernel'])[0]+m.p['dense/bias']
        indices=sorted(assignments);selected=torch.stack([raw[i,j] for i,j in indices]);wh=torch.tensor(np.stack([assignments[k][1] for k in indices]));xy=torch.tensor(np.stack([assignments[k][2] for k in indices]))
        if c['task']=='text':
            # Retained historical complete-text objective: all 64x64 heatmap
            # cells (including padding); normalize focal by positive count.
            heat=raw[:,:,1];prob=heat.sigmoid();gold=torch.zeros_like(heat)
            for i,j in indices:gold[i,j]=1
            focal=(.25*(1-prob).pow(2)*torch.nn.functional.softplus(-heat)*gold+.75*prob.pow(2)*torch.nn.functional.softplus(heat)*(1-gold)).sum()/max(1,len(indices))
            loss=focal+torch.nn.functional.smooth_l1_loss(selected[:,4:6].abs(),wh)+torch.nn.functional.smooth_l1_loss(selected[:,8:10],xy)
        else:
            heat=selected[:,0];prob=heat.sigmoid()
            loss=(.25*(1-prob).pow(2)*torch.nn.functional.softplus(-heat)).mean()+torch.nn.functional.smooth_l1_loss(selected[:,2:4].abs(),wh)+torch.nn.functional.smooth_l1_loss(selected[:,6:8],xy)
    else:
        d=enc['D'];ms=enc['ms'];u=ms[4]*(torch.nn.functional.interpolate(d,scale_factor=2,mode='nearest')+r.pw(enc['S4'],m.p['dense/edge/kernel']))
        proto=m.head(u,'proto',ms[4])[0];coef=m.head(d,'coef',ms[8])[0]
        instances=[i for i in sample.get('instances',[]) if not i['crowd'] and not i['ignored'] and i['mask']]
        if not instances:instances=[dict(id='historical',mask=sample['trimap'],bbox=None)]
        losses=[]
        for instance in instances:
            if instance['bbox'] is None:b=meta['box_canvas']
            else:
                bb=np.array(instance['bbox'],np.float32);bb[::2]=bb[::2]*np.float32(meta['w'])/np.float32(sample['size'][0])/np.float32(512);bb[1::2]=bb[1::2]*np.float32(meta['h'])/np.float32(sample['size'][1])/np.float32(512);b=bb.tolist()
            ci=min(63,int((b[1]+b[3])/2*64));cj=min(63,int((b[0]+b[2])/2*64));logits=torch.einsum('r,rhw->hw',coef[:,ci,cj],proto)
            label=np.array(Image.open(instance['mask']));h,w=label.shape;cw,ch=meta['w'],meta['h']
            x=(np.arange(128)+.5)*4;y=(np.arange(128)+.5)*4
            px=np.minimum(w-1,(x*w/cw).astype(int));py=np.minimum(h-1,(y*h/ch).astype(int));sampled=label[py[:,None],px[None,:]]
            valid=(y[:,None]<ch)&(x[None,:]<cw)&(sampled!=3)
            pos=(np.arange(128)+.5)/128;inside=(pos[:,None]>=b[1])&(pos[:,None]<=b[3])&(pos[None,:]>=b[0])&(pos[None,:]<=b[2])
            inside[min(127,int((b[1]+b[3])/2*128)),min(127,int((b[0]+b[2])/2*128))]=True
            scope=torch.tensor((valid&inside).astype(np.float32));target=torch.tensor((sampled==1).astype(np.float32))
            item=(torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')*scope).sum()/scope.sum()
            if c.get('mask_dice_weight',0)>0:
                probability=logits.sigmoid()*scope;gold=target*scope
                item=item+c['mask_dice_weight']*(1-(2*(probability*gold).sum()+1e-6)/(probability.sum()+gold.sum()+1e-6))
            losses.append(item)
        loss=torch.stack(losses).mean()
    loss.backward();native_arrays=load_file(pathlib.Path(a.native).with_suffix('.safetensors'));groups=[]
    for name,leaf in leaves.items():
        reference=leaf.grad;assert reference is not None,'disconnected independent reference'
        native=native_arrays[name];delta=native-reference
        max_abs=float(delta.abs().max());relative=float(delta.norm()/reference.norm().clamp_min(1e-30));peak=float(delta.abs().max()/reference.abs().max().clamp_min(1e-30))
        verified=(relative<.003 and peak<.003) or max_abs<1e-6
        groups.append(dict(parameter=name,parameters=reference.numel(),native_norm=float(native.norm()),reference_norm=float(reference.norm()),max_absolute=max_abs,l2_relative=relative,peak_scaled=peak,verified=verified,negated_gradient_rejected=bool((native+reference).norm()>max(1e-6,.003*reference.norm()))))
    native_meta=json.loads(pathlib.Path(a.native).read_text())
    result=dict(rgb_identity=rgb_identity,cq_forward=cq_forward,task=c['task'],sample=a.sample,native_loss=native_meta['loss'],reference_loss=float(loss.detach()),groups=groups,verified=all(g['verified'] for g in groups),scope='pinned original image graph to explicit supervised loss; discrete geometry fixed; selected original leaves only',producer_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(pathlib.Path(a.reference).read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(pathlib.Path(c['manifest']).read_bytes()).hexdigest())
    if len(groups)==1:result.update(groups[0])
    write_exclusive_json(out,result,indent=2)
    assert result['verified'],result
    print(json.dumps(result,indent=2))



if __name__=='__main__':main()
