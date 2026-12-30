#!/usr/bin/env python3
"""Independent dense-dequantized original cross-attention residual reference.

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
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True)
    p.add_argument('--archive',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--capture',required=True)
    p.add_argument('--capture-sha256',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    out=require_absent(a.output,'--output')
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_archive(a.archive)
    verify_checkpoint(a.checkpoint)
    verify_input_file('--capture', a.capture, a.capture_sha256)
    r=load_verified_reference(a.reference,'mirage_reference')
    import numpy as np
    from safetensors.numpy import load_file
    sha=lambda p:sha256_file(pathlib.Path(p))
    arc=r.Archive(a.archive);fp=load_file(a.checkpoint)
    c=json.loads(pathlib.Path(a.capture).read_text())
    M=np.array(c['memory'],dtype=np.float64);valid=np.array(c['valid'])
    def norm(x,s):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)*(1+s)
    def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-700,700)))
    # Capture real pre-cross-attention inputs without changing any operator.
    import torch
    torch.set_num_threads(1)
    model=r.Mirage(a.checkpoint)
    original_norm=r.zc_norm
    pointers={model.p['stack/layers/block/cross_norm/scale'][l].data_ptr():l for l in (0,7)}
    queries={}
    def capture_norm(x,scale,dim=-1):
        if scale.data_ptr() in pointers and x.numel()==512:
            queries[pointers[scale.data_ptr()]]=x.detach().reshape(-1).numpy().copy().astype(np.float64)
        return original_norm(x,scale,dim)
    r.zc_norm=capture_norm
    try:
        decoder=r.Decoder(model,torch.tensor(c['memory']),torch.tensor(c['valid']))
        for token in c['prefix']+c['generated'][:4]:decoder.step(token)
    finally:r.zc_norm=original_norm
    assert set(queries)=={0,7}
    cases=[]
    for layer,input_source in [(0,'controlled'),(7,'controlled'),(0,'real_decoder_hidden'),(7,'real_decoder_hidden')]:
        b=238+10*layer
        # Verify all floating record identities against actual FP16 checkpoint rounding.
        names=['cross_norm/scale','cross_attn/q_norm/scale','cross_attn/k_norm/scale','post_cross_norm/scale','cross_gate']
        for offset,name in zip((0,6,7,8,9),names):
            assert np.array_equal(arc.array(b+offset).reshape(-1),fp['stack/layers/block/'+name][layer].astype(np.float16).astype(np.float64).reshape(-1))
        x=(np.sin(np.arange(512)*.17)*.5).astype(np.float32).astype(np.float64) if input_source=='controlled' else queries[layer]
        def run(compact):
            pre='stack/layers/block/'
            scalar=lambda off,name:arc.array(b+off) if compact else fp[pre+name][layer].astype(np.float64)
            mat=lambda off,name:arc.array(b+off) if compact else fp[pre+'cross_attn/'+name+'_proj/kernel'][layer].T.astype(np.float64)
            xc=norm(x,scalar(0,'cross_norm/scale'))
            q=norm((xc@mat(1,'q').T).reshape(8,48),scalar(6,'cross_attn/q_norm/scale'))
            k=norm((M@mat(2,'k').T).reshape(-1,8,48),scalar(7,'cross_attn/k_norm/scale'))
            v=(M@mat(3,'v').T).reshape(-1,8,64)
            scores=np.einsum('hd,mhd->hm',q,k)/np.sqrt(48)
            scores[:,~valid]=-np.inf
            scores=np.exp(scores-np.max(scores,axis=1,keepdims=True));scores/=scores.sum(axis=1,keepdims=True)
            o=np.einsum('hm,mhd->hd',scores,v).reshape(512)
            ca=(o*sigmoid(xc@mat(4,'gate').T))@mat(5,'out').T
            return x+sigmoid(scalar(9,'cross_gate'))*norm(ca,scalar(8,'post_cross_norm/scale'))
        output=run(True);fp32=run(False)
        cases.append(dict(layer=layer,input_source=input_source,input=x.tolist(),memory=M.tolist(),valid=valid.tolist(),output=output.tolist(),fp32_output=fp32.tolist(),records=list(range(b,b+10))))
    write_exclusive_text(a.output, json.dumps(dict(archive_sha256=sha(a.archive),reference_sha256=sha(a.reference),checkpoint_sha256=sha(a.checkpoint),cases=cases),indent=2)+'\n')


if __name__=='__main__':main()
