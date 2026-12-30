#!/usr/bin/env python3
"""Independent FP32 execution of the released ordered form protocol.

Attribution/modification notice: this recipe restates the pinned Oasis `oasis.cpp` `fill_form`
protocol (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; oasis.cpp SHA-256
23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f, lines 3313 onward) and
executes the pinned Python reference decoder through --reference. Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: product-owned loader (no private capture helper dependency),
explicit verified inputs and exclusive output; arithmetic follows the pinned reference.

All supplied inputs are verified by SHA-256 before import/parse. Expected digests for the capture
and fields inputs must be supplied explicitly because no reviewed pin for them is admitted yet.
"""
import argparse
import copy
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    ARCHIVE_SHA256,
    CHECKPOINT_SHA256,
    REFERENCE_SHA256,
    load_verified_reference,
    require_absent,
    sha256_file,
    verify_archive,
    verify_checkpoint,
    verify_input_file,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference_compact_probe import semantic_tokenizer  # noqa: E402


def load_reference_model(r, checkpoint, archive, compact_weights=False):
    """Product-owned FP32/compact-weight loader (product-owned loader).

    Verifies the checkpoint and archive identities once more before constructing the model.
    """
    import torch
    verify_checkpoint(checkpoint)
    verify_archive(archive)
    m = r.Mirage(checkpoint)
    if compact_weights:
        arc = r.Archive(archive)
        fp32 = {'dense/out/kernel', 'dense/bias', 'dense/protos/kernel',
                'dense/coef/kernel', 'reader/out/bias'}
        for name, value in m.p.items():
            if value.dtype.is_floating_point and name not in fp32:
                m.p[name] = value.half().float()
        for item in r.cq_plan():
            v = arc.array(item['entry'])
            if item['how'] == 'T':
                v = v.T
            elif item['how'] == 'T_per_layer':
                v = v.reshape(8, -1, 2048).transpose(0, 2, 1)
            name = item['name']
            if item['layer'] is None:
                m.p[name] = torch.tensor(v.reshape(m.p[name].shape), dtype=torch.float32)
            else:
                m.p[name][item['layer']] = torch.tensor(v, dtype=torch.float32)
        m.T = m.p['embedding/embedding']
    return m


def fork(d):
    other=copy.copy(d)
    other.tokens=list(d.tokens)
    other.K=[list(x) for x in d.K];other.V=[list(x) for x in d.V]
    other.raw=[{k:list(v) for k,v in row.items()} for row in d.raw]
    other.engram_v={k:list(v) for k,v in d.engram_v.items()}
    return other


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['reference','checkpoint','archive','capture','fields','output']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--capture-sha256',required=True)
    p.add_argument('--fields-sha256',required=True)
    p.add_argument('--compact-weights',action='store_true')
    a=p.parse_args()
    out=require_absent(a.output,'--output')
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_checkpoint(a.checkpoint)
    verify_archive(a.archive)
    verify_input_file('--capture', a.capture, a.capture_sha256)
    verify_input_file('--fields', a.fields, a.fields_sha256)
    r=load_verified_reference(a.reference,'mirage_reference')
    import torch
    torch.set_num_threads(1)
    model=load_reference_model(r,a.checkpoint,a.archive,a.compact_weights);vocab=r.vocab_of(r.Archive(a.archive));sp=semantic_tokenizer(vocab)
    c=json.load(open(a.capture));fields=json.load(open(a.fields))
    memory=torch.tensor(c['memory']);valid=torch.tensor(c['valid'])
    dec=r.Decoder(model,memory,valid)
    parts=[]
    for f in fields:
        name=f['name'];kind=f['type']
        suffix={'choice':lambda:'='+'|'.join(f['choices']),
                'count':lambda:f"#{f['minimum']}..{f['maximum']}",
                'text':lambda:f"${f['max_length']}", 'box':lambda:'@'+f['of']}[kind]()
        parts.append(name+suffix)
    line='? '+'; '.join(parts)+'\n';prompt=[vocab.bos,vocab.lang_ids['en']]+sp.encode(line)
    allowed=torch.ones(8299,dtype=torch.bool);allowed[list(vocab.lang_ids.values())]=False
    allowed[vocab.ref_base:]=False;allowed[c['refs']]=True
    no_refs=allowed.clone();no_refs[vocab.ref_base:]=False
    lp=lambda logits,tok,mask:float(torch.log_softmax(logits.double().masked_fill(~mask,-float('inf')),0)[tok])
    start=time.perf_counter()
    for tok in prompt:logits=dec.step(tok)
    out_fields=[];newline=sp.encode('\n')
    for i,f in enumerate(fields):
        last=i+1==len(fields);term=[vocab.eos] if last else newline
        for tok in sp.encode(f['name']+'='):logits=dec.step(tok)
        result=dict(name=f['name'],candidates=[])
        if f['type'] in ['choice','count']:
            cands=f['choices']+['-'] if f['type']=='choice' else [str(x) for x in range(f['minimum'],f['maximum']+1)]
            for value in cands:
                toks=sp.encode(value)+term;d=fork(dec);lg=logits;score=0.;without=0.
                for k,tok in enumerate(toks):
                    part=lp(lg,tok,allowed);score+=part
                    if k<len(toks)-len(term):without+=part
                    if k+1<len(toks):lg=d.step(tok)
                result['candidates'].append(dict(value=value,tokens=toks,log_probability=score,without_terminator=without))
            scores=torch.tensor([x['log_probability'] for x in result['candidates']],dtype=torch.float64)
            probs=scores.softmax(0).tolist();best=int(scores.argmax())
            for item,prob in zip(result['candidates'],probs):item['conditional_probability']=prob
            selected=result['candidates'][best];answer=selected['tokens']
            result['value']=None if selected['value']=='-' else int(selected['value']) if f['type']=='count' else selected['value']
        elif f['type']=='text':
            gen=[];score=0.;ended=False
            for _ in range(4*f['max_length']+8):
                tok=int(logits.masked_fill(~no_refs,-float('inf')).argmax());score+=lp(logits,tok,no_refs)
                if tok in [term[0],vocab.eos,newline[0]]:ended=True;break
                gen.append(tok);logits=dec.step(tok)
                if len(vocab.decode(gen))>=f['max_length']:break
            if not ended:score+=lp(logits,term[0],no_refs)
            result['value']=vocab.decode(gen);result['log_probability']=score;answer=term
        else:
            refs=c['refs']
            if refs:
                best=int(logits[refs].argmax());ref=refs[best]
                result['reference']=ref;result['probability']=float(logits[refs].double().softmax(0)[best]);answer=[ref]+term
            else:result['reference']=None;answer=sp.encode('-')+term
        if not last:
            for tok in answer:logits=dec.step(tok)
        out_fields.append(result)
    with out.open('x', encoding='utf-8') as f:
        json.dump(dict(prompt=line,prompt_tokens=prompt,fields=out_fields,seconds=time.perf_counter()-start),f,indent=2)


if __name__=='__main__':main()
