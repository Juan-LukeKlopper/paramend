#!/usr/bin/env python3
"""Independent pinned Oasis execution with dense dequantized original decoder records.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62, and/or oasis.cpp SHA-256
23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit bounds and error checks;
upstream arithmetic follows the pinned reference. All inputs are verified by SHA-256 before
import/parse; the output must be a fresh path.
"""
import argparse, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_guard import (  # noqa: E402
    load_verified_reference,
    require_absent,
    sha256_file,
    verify_archive,
    verify_checkpoint,
    verify_input_file,
)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['reference','archive','checkpoint','output']:p.add_argument('--'+k,required=True)
    p.add_argument('--capture')
    p.add_argument('--capture-sha256')
    a=p.parse_args()
    out=require_absent(a.output,'--output')
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_archive(a.archive)
    verify_checkpoint(a.checkpoint)
    if a.capture:
        if not a.capture_sha256:
            raise SystemExit('--capture requires --capture-sha256')
        verify_input_file('--capture', a.capture, a.capture_sha256)
    r=load_verified_reference(a.reference,'pinned_oasis')
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sha=lambda f:sha256_file(Path(f))
    arc=r.Archive(a.archive);m=r.Mirage(a.checkpoint);original=r.Mirage(a.checkpoint)
    # Use the independent upstream dequantizer, never Paramend's packed arithmetic.
    for name,t in m.p.items():
        if name.startswith(('stack/','engrams_')):m.p[name]=t.half().float()
    for item in r.cq_plan():
        name=item['name']
        if not name.startswith(('stack/','engrams_','embedding/')):continue
        w=arc.array(item['entry'])
        if item['how']=='T':w=w.T
        elif item['how']=='T_per_layer':w=w.reshape(8,-1,2048).transpose(0,2,1)
        if item['layer'] is None:m.p[name]=torch.tensor(w.reshape(m.p[name].shape),dtype=torch.float32)
        else:m.p[name][item['layer']]=torch.tensor(w,dtype=torch.float32)
    m.T=m.p['embedding/embedding']
    # Controls: positional floats must exactly match original rounded controls.
    for record,name in [(217,'a_pre'),(218,'a_post'),(219,'a_res'),(220,'b_pre'),(221,'b_post'),(222,'b_res')]:
        assert np.array_equal(arc.array(record).reshape(-1),m.p['stack/mhc_'+name].numpy().reshape(-1)),name
    memory=(np.sin(np.arange(3*512)*.013)*.2).reshape(3,512).astype(np.float32)
    valid=[True,False,True];tokens=[1,24,55,24,55,24,55,99,24,55,24,55,24]
    if a.capture:
        capture=json.loads(Path(a.capture).read_text());memory=np.array(capture['memory'],dtype=np.float32);valid=capture['valid'];tokens=(capture['prefix']+capture['generated'])[:13]
    d=r.Decoder(m,torch.tensor(memory),torch.tensor(valid))
    dense_fp32=r.Decoder(original,torch.tensor(memory),torch.tensor(valid))
    cases=[]
    with torch.inference_mode():
        for i,tok in enumerate(tokens):
            logits=d.step(tok).numpy();fp32=dense_fp32.step(tok).numpy()
            if i in [0,1,2,6,12]:cases.append(dict(tokens=tokens[:i+1],logits=logits.tolist(),fp32_logits=fp32.tolist()))
    vocab=r.vocab_of(arc);allowed=np.ones(vocab.size,dtype=bool);allowed[list(vocab.lang_ids.values())]=False;allowed[vocab.ref_base:]=False
    prefix=[vocab.bos,vocab.lang_ids['en']];generation=[];g=r.Decoder(m,torch.tensor(memory),torch.tensor(valid))
    for tok in prefix:lg=g.step(tok)
    for _ in range(8):
        tok=int(lg.masked_fill(~torch.tensor(allowed),-float('inf')).argmax());generation.append(tok)
        if tok==vocab.eos:break
        lg=g.step(tok)
    indices=[dict(tokens=tokens[:i+1],oi=oi,order=order,head=h,index=r.engram_index(tokens,i,oi,order,h)) for i in range(len(tokens)) for oi,order in enumerate([2,3]) for h in range(2)]
    collision={}
    for t in range(8299):
        ix=r.engram_index([t,42],1,0,2,0)
        if ix in collision:
            indices += [dict(tokens=[v,42],oi=0,order=2,head=0,index=ix) for v in [collision[ix],t]];break
        collision[ix]=t
    lookups=[dict(record=record,row=row,values=arc.array(record)[row].tolist()) for record,row in [(0,0),(0,8298),(228,0),(228,73727),(232,0),(232,73727)]]
    out=dict(lookups=lookups,generation=dict(prefix=prefix,allowed=allowed.tolist(),eos=vocab.eos,expected=generation),indices=indices,archive_sha256=sha(a.archive),checkpoint_sha256=sha(a.checkpoint),reference_sha256=sha(a.reference),comparison='A: independent dense same quantized weights; FP32 activations/KV',memory=memory.reshape(-1).tolist(),valid=valid,cases=cases)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing fixture: {out}")
    with out.open('x', encoding='utf-8') as f:
        json.dump(out, f)
if __name__=='__main__':main()
