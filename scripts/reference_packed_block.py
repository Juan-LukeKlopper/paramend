#!/usr/bin/env python3
"""Independent dense-dequantized original non-Engram decoder block fixtures.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62, and/or oasis.cpp SHA-256
23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit bounds and error checks;
upstream arithmetic follows the pinned reference. All inputs are verified by SHA-256 before
import/parse; the output must be a fresh path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    load_verified_reference,
    require_absent,
    sha256_file,
    verify_archive,
    verify_checkpoint,
    verify_input_file,
    write_exclusive_text,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['reference','archive','checkpoint','capture','output']:
        p.add_argument('--'+key,required=True)
    p.add_argument('--capture-sha256',required=True)
    a = p.parse_args()
    out = require_absent(a.output, '--output')
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_archive(a.archive)
    verify_checkpoint(a.checkpoint)
    verify_input_file('--capture', a.capture, a.capture_sha256)
    r = load_verified_reference(a.reference, 'mirage_reference')
    import numpy as np
    import torch
    from safetensors.numpy import load_file
    torch.set_num_threads(1)
    sha=lambda f:sha256_file(Path(f))
    arc=r.Archive(a.archive);fp=load_file(a.checkpoint)
    c=json.loads(Path(a.capture).read_text());memory=np.array(c['memory']);base_valid=np.array(c['valid'])
    original_block=r.Decoder._block;real_inputs={};model=r.Mirage(a.checkpoint)
    def capture_block(self,layer,u,t):
        if layer in [0,6]:real_inputs.setdefault(layer,[]).append(u.detach().numpy().copy().astype(np.float64))
        return original_block(self,layer,u,t)
    r.Decoder._block=capture_block
    try:
        decoder=r.Decoder(model,torch.tensor(memory,dtype=torch.float32),torch.tensor(base_valid))
        for token in (c['prefix']+c['generated'])[:7]:decoder.step(token)
    finally:r.Decoder._block=original_block
    assert all(len(real_inputs[layer])==7 for layer in [0,6])
    pre='stack/layers/block/'
    names=['ZCRMSNorm_0/scale','self_attn/q_proj/kernel','self_attn/k_proj/kernel','self_attn/v_proj/kernel','self_attn/q_taps','self_attn/k_taps','self_attn/v_taps','self_attn/q_norm/scale','self_attn/k_norm/scale','self_attn/gate_proj/kernel','self_attn/out_proj/kernel','post_attn_norm/scale','attn_gate','pre_hada_norm/scale']+['hadamard_mlp/'+n for n in ['d1','d2','b2','d3','d4','w1a','w1b','w2a','w2b','w3a','w3b','cond_v','cond_u']]
    cross_names=['cross_norm/scale']+['cross_attn/'+n+'_proj/kernel' for n in ['q','k','v','gate','out']]+['cross_attn/q_norm/scale','cross_attn/k_norm/scale','post_cross_norm/scale','cross_gate']
    cases=[];mapping=[]
    for layer in [0,6]:
        b=1+27*layer; cb=238+10*layer
        w={}
        for record,name in list(enumerate(names,b))+list(enumerate(cross_names,cb)):
            compact=arc.array(record);original=fp[pre+name][layer]
            quant=arc.entries[record].dtype=='cq'
            if quant: compact=compact.T
            else: assert np.array_equal(compact.reshape(-1),original.astype(np.float16).astype(np.float64).reshape(-1)), (record,name)
            w[name]=compact
            mapping.append(dict(layer=layer,record=record,name=pre+name,precision=arc.entries[record].dtype,bytes=arc.entries[record].nbytes))
        def norm(x,s):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)*(1+s)
        def sig(x):return 1/(1+np.exp(-np.clip(x,-700,700)))
        def soft(x):
            v=np.exp(x-x.max(axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)
        specs=[(length,'controlled',(np.sin(np.arange(length*512)*.017)*.5).reshape(length,512).astype(np.float32).astype(np.float64),base_valid.copy()) for length in [1,7]]
        specs.append((7,'real_fp32_block_inputs',np.stack(real_inputs[layer]),base_valid.copy()))
        masked=base_valid.copy();masked[::5]=False
        specs.append((7,'masked_memory_control',np.stack(real_inputs[layer]),masked))
        for length,input_source,x,valid in specs:
            def run(p):
                xn=norm(x,p['ZCRMSNorm_0/scale']);qkv=[]
                for name,heads,hd in [('q',8,48),('k',2,48),('v',2,64)]:
                    raw=xn@p['self_attn/'+name+'_proj/kernel'];acc=np.zeros_like(raw);taps=p['self_attn/'+name+'_taps']
                    for delay in range(3):
                        if delay<length:acc[delay:]+=raw[:length-delay]*taps[delay]
                    z=acc.reshape(length,heads,hd)
                    if name!='v':
                        z=norm(z,p['self_attn/'+name+'_norm/scale']);angle=np.arange(length)[:,None,None]/100000**(np.arange(24)[None,None,:]*2/48)
                        aa,bb=z[:,:,:24],z[:,:,24:];z=np.concatenate([aa*np.cos(angle)-bb*np.sin(angle),bb*np.cos(angle)+aa*np.sin(angle)],axis=-1)
                    qkv.append(z)
                out=[]
                for h in range(8):
                    scores=qkv[0][:,h]@qkv[1][:,h//4].T/np.sqrt(48);scores[np.triu_indices(length,1)]=-np.inf
                    out.append(soft(scores)@qkv[2][:,h//4])
                z=x+sig(p['attn_gate'])*norm((np.concatenate(out,axis=1)*sig(xn@p['self_attn/gate_proj/kernel']))@p['self_attn/out_proj/kernel'],p['post_attn_norm/scale'])
                xc=norm(z,p['cross_norm/scale']);q=norm((xc@p['cross_attn/q_proj/kernel']).reshape(length,8,48),p['cross_attn/q_norm/scale']);k=norm((memory@p['cross_attn/k_proj/kernel']).reshape(-1,8,48),p['cross_attn/k_norm/scale']);v=(memory@p['cross_attn/v_proj/kernel']).reshape(-1,8,64)
                out=[]
                for h in range(8):
                    scores=q[:,h]@k[:,h].T/np.sqrt(48);scores[:,~valid]=-np.inf;out.append(soft(scores)@v[:,h])
                z+=sig(p['cross_gate'])*norm((np.concatenate(out,axis=1)*sig(xc@p['cross_attn/gate_proj/kernel']))@p['cross_attn/out_proj/kernel'],p['post_cross_norm/scale'])
                hx=norm(z,p['pre_hada_norm/scale']);h={n:p['hadamard_mlp/'+n] for n in ['d1','d2','b2','d3','d4','w1a','w1b','w2a','w2b','w3a','w3b','cond_v','cond_u']}
                kron=lambda v,a,b:np.einsum('ij,tjk,kl->til',a.T,v.reshape(-1,16,32),b).reshape(-1,512)
                cond=1+soft(hx@h['cond_v'])@h['cond_u'];u=kron(h['d1']*hx,h['w1a'],h['w1b'])[:,arc.array(226).astype(int)];u=h['d2']*cond*u+h['b2'];u=kron(u*sig(u),h['w2a'],h['w2b'])[:,arc.array(227).astype(int)];u=h['d4']*kron(h['d3']*u,h['w3a'],h['w3b'])
                return z+u
            output=run(w);original={n:fp[pre+n][layer].astype(np.float64) for n in w};fp32=run(original)
            cases.append(dict(layer=layer,length=length,input_source=input_source,input=x.reshape(-1).tolist(),memory=memory.reshape(-1).tolist(),valid=valid.tolist(),output=output.reshape(-1).tolist(),fp32_output=fp32.reshape(-1).tolist()))
    write_exclusive_text(a.output, json.dumps(dict(archive_sha256=sha(a.archive),checkpoint_sha256=sha(a.checkpoint),reference_sha256=sha(a.reference),mapping=mapping,cases=cases))+'\n')


if __name__=='__main__':main()
