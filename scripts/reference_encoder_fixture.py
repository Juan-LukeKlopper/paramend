#!/usr/bin/env python3
"""Staged encoder fixtures, plus the independent float64 execution of the staged chains.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit verified paths and
exclusive outputs; upstream arithmetic follows the pinned reference.

Fixtures use pinned reference methods, with only the spatial register boundary adapted when a
smaller canvas is explicitly requested. Full512 cases call top_block unchanged. Gradient samples
plus full norms cover every parameter while bounding fixture size; input gradients are complete.
All supplied reference/checkpoint/diagnostic inputs are SHA-256 verified before import/parse; the
output directory must be fresh and no file is overwritten. No network access is performed.
"""
import argparse, hashlib, inspect, json, math, os, sys, textwrap
import numpy as np
import torch
sys.path.insert(0,os.path.dirname(__file__))
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'verify'))
from recipe_guard import (  # noqa: E402
    directory_digest,
    require_absent,
    verify_checkpoint,
    verify_input_file,
)
import reference_compact_fixtures as C
R=None
D_MODEL=512
FIXTURE_DIR=None

def summary(g):
    a=g.detach().flatten()
    idx=sorted(set([0,len(a)//7,len(a)//3,len(a)//2,2*len(a)//3,len(a)-1,min(32,len(a)-1),min(65*256+32,len(a)-1)]))
    return dict(indices=idx,values=[float(a[i]) for i in idx],l2=float(a.norm()),max_abs=float(a.abs().max()))

# ------------------------------------------------------- reference emulation for the diagnosis
def walsh_matrix(dtype):
    """The pinned sequency Walsh matrix in `dtype`, built from the reference's own hadamard()."""
    perm=C._sequency_index(D_MODEL)
    natural=torch.tensor(np.array(R.hadamard(D_MODEL)),dtype=torch.float64)
    return natural[torch.tensor(np.asarray(perm))].to(dtype)

def band_op(u,w,dense):
    """`band` exactly as the reference writes it, or the same operator as a dense [C,C] matmul.

    The dense form is `M[out,in] = w[in, out-in+r]` applied on the right. It is the same
    mathematics with a different summation order, so any difference it produces is arithmetic,
    never semantic.
    """
    if not dense:
        return R.band(u,w)
    channels,taps=w.shape[0],w.shape[1]; radius=(taps-1)//2
    col=torch.arange(channels)[None,:].expand(taps,channels)
    tap=torch.arange(taps)[:,None].expand(taps,channels)
    out=col+tap-radius; keep=(out>=0)&(out<channels)
    matrix=torch.zeros(channels,channels,dtype=w.dtype)
    matrix[out[keep],col[keep]]=w[col[keep],tap[keep]]
    return u@matrix

def hconv_op(x,p,pre,W,dense):
    """Mirage.hconvglu with explicit parameters and the Walsh matrix passed in."""
    u=x@W
    gate=torch.nn.functional.gelu(band_op(u,p[pre+'/gate_conv'],dense)+p[pre+'/gate_bias'],
                                  approximate='tanh')
    value=band_op(u,p[pre+'/value_conv'],dense)
    return band_op(gate*value,p[pre+'/out_conv'],dense)@W

def rope2(t,rows,cols,n,dt):
    """pairs16 2D rotary positions on the spatial tokens, registers untouched."""
    ft=torch.float64 if dt==torch.float64 else torch.float32
    c=t[:,:,:n]
    freqs=1.0/(10000.0**(torch.arange(0,16,2,dtype=ft)/16))
    ang=torch.cat([rows.to(ft)[:,None]*freqs,cols.to(ft)[:,None]*freqs],-1)
    cs,sn=ang.cos(),ang.sin()
    x1,x2=c[...,:16],c[...,16:]
    return torch.cat([torch.cat([x1*cs-x2*sn,x2*cs+x1*sn],-1),t[:,:,n:]],2)

def top_block_op(p,W,Z,l,valid,rows,cols,n,dense):
    """Mirage.top_block, dtype-generic, with the same operation order as the reference."""
    pre=f'top_{l}'; T=Z.shape[1]; dt=Z.dtype
    z=R.zc_norm(Z,p[pre+'/attn_norm/scale'],-1)
    q=(z@p[pre+'/self_attn/q_proj/kernel']).view(1,T,4,32).transpose(1,2)
    k=(z@p[pre+'/self_attn/k_proj/kernel']).view(1,T,1,32).transpose(1,2)
    v=(z@p[pre+'/self_attn/v_proj/kernel']).view(1,T,1,64).transpose(1,2)
    q=rope2(R.zc_norm(q,p[pre+'/self_attn/q_norm/scale'],-1),rows,cols,n,dt)
    k=rope2(R.zc_norm(k,p[pre+'/self_attn/k_norm/scale'],-1),rows,cols,n,dt)
    s=(q@k.transpose(-1,-2))/math.sqrt(32)
    s=s.masked_fill(~valid.view(1,1,1,T),float('-inf'))
    o=(s.softmax(-1)@v).transpose(1,2).reshape(1,T,256)
    a=(o*torch.sigmoid(z@p[pre+'/self_attn/gate_proj/kernel']))@p[pre+'/self_attn/out_proj/kernel']
    mv=valid.view(1,T,1).to(dt)
    zt=Z+mv*torch.sigmoid(p[pre+'/attn_gate'])*R.zc_norm(a,p[pre+'/post_attn_norm/scale'],-1)
    return zt+mv*hconv_op(R.zc_norm(zt,p[pre+'/hconv_norm/scale'],-1),p,pre+'/hconv',W,dense)

def body_block_op(p,W,X,i,mu,dense):
    """Mirage.body_block, dtype-generic, with the same operation order as the reference."""
    pre=f'body_{i}'
    Z=R.cnorm(X,p[pre+'/mix_norm/scale'])
    v=R.dwconv(Z,p[pre+'/mix/dw_value'])+p[pre+'/mix/b_value'].view(1,-1,1,1)
    g=R.dwconv(Z,p[pre+'/mix/dw_gate'])+p[pre+'/mix/b_gate'].view(1,-1,1,1)
    xt=(X+mu*R.dwconv(v*torch.nn.functional.silu(g),p[pre+'/mix/dw_down'])).permute(0,2,3,1)
    H=hconv_op(R.zc_norm(xt,p[pre+'/hconv_norm/scale'],-1),p,pre+'/hconv',W,dense)
    mm=mu.permute(0,2,3,1)
    r=torch.sqrt(((mm*H)**2).sum((1,2),keepdim=True)+R.EPS)
    gain=H+p[pre+'/grn/gamma']*H*r/(r.mean(-1,keepdim=True)+R.EPS)+p[pre+'/grn/beta']
    return (xt+mm*gain).permute(0,3,1,2)

def chain(kind,p,W,start,depths,dense,valid=None,rows=None,cols=None,n=None):
    """Run a staged chain and keep the output at each requested depth."""
    out={}; x=start
    for i in range(max(depths)):
        if kind=='top':
            x=top_block_op(p,W,x,i,valid,rows,cols,n,dense)
        else:
            x=body_block_op(p,W,x,i,mu=p['__mask__'],dense=dense)
        if i+1 in depths: out[i+1]=x
    return out

# --------------------------------------------------------------------------------- diagnosis
def _stats(actual,reference):
    diff=(actual-reference).double()
    absd=diff.abs()
    refmax=float(reference.abs().max()); refl2=float(reference.double().pow(2).sum().sqrt())
    flat=absd.flatten(); k=min(5,int(flat.numel()))
    top=torch.topk(flat,k).indices.tolist()
    worst=[]
    for i in top:
        a=float(actual.flatten()[i]); b=float(reference.flatten()[i])
        worst.append(dict(index=int(i),actual=a,reference=b,absolute_error=abs(float(diff.flatten()[i])),
                          reference_absolute=abs(b),
                          relative_error=(abs(a-b)/abs(b) if b!=0 else None)))
    return dict(max_absolute=float(absd.max()),
                rms=float(absd.pow(2).sum().sqrt()/max(1,reference.numel())**0.5),
                max_absolute_scaled_to_reference_max=(float(absd.max())/refmax if refmax else None),
                reference_max_absolute=refmax,reference_l2=refl2,worst=worst)

def gradient_diagnosis(top,xt0,valid,rows,cols,n,m,report):
    """Reference float32 versus float64 gradients of the same loss through the same 12 blocks.

    The fixture's own gradient samples are the reference's float32 answer; `ref64` is the exact
    gradient of the same mathematics. `reimpl32` must reproduce the fixture (harness check).
    Two allowances are measured on the reference's own float32 error: the element-scaled
    `3e-5 + 2e-5*|g|` form and the tensor-max-scaled `3e-5 + 1e-4*max|g|` form the native
    verifier uses.
    """
    results={}
    for label,dt in (('reimpl32',torch.float32),('ref64',torch.float64)):
        p={k:v.detach().clone().to(dt).requires_grad_(True)
           for k,v in m.p.items()
           if k.startswith('top_') and int(k.split('_')[1].split('/')[0])<12}
        W=walsh_matrix(dt)
        x=xt0.to(dt).clone().requires_grad_(True)
        y=chain('top',p,W,x,(12,),False,valid=valid,rows=rows,cols=cols,n=n)[12]
        target=torch.linspace(-1,1,y.numel(),dtype=dt).reshape(y.shape)
        loss=(y*target).mean()
        names=list(p)
        gs=torch.autograd.grad(loss,[p[k] for k in names]+[x])
        results[label]={k:g.detach() for k,g in zip(names+['__input__'],gs)}
    samples={}
    for name,summary in top['gradients'].items():
        g32=results['reimpl32'][name].flatten();g64=results['ref64'][name].flatten()
        rows=[]
        for pos,idx in enumerate(summary['indices']):
            ref=float(summary['values'][pos]);a=float(g32[idx]);b=float(g64[idx])
            rows.append(dict(index=int(idx),reference_f32=ref,reference_f64=b,reimplemented_f32=a,
                             reimplemented32_vs_fixture=abs(a-ref),reference_f32_vs_f64=abs(ref-b)))
        samples[name]=dict(rows=rows,max_abs=summary['max_abs'])
    element_scaled={};max_scaled={}
    for name,entry in samples.items():
        for row in entry['rows']:
            err=row['reference_f32_vs_f64'];ref=row['reference_f32']
            e=err/(3e-5+2e-5*abs(ref)); t=err/(3e-5+1e-4*entry['max_abs'])
            row['element_scaled_ratio']=e;row['tensor_scaled_ratio']=t
            item=dict(row,label=name)
            if not element_scaled or e>element_scaled['ratio']: element_scaled=dict(item,ratio=e)
            if not max_scaled or t>max_scaled['ratio']: max_scaled=dict(item,ratio=t)
    total=sum(len(v['rows']) for v in samples.values())
    over_element=sum(1 for v in samples.values() for r in v['rows'] if r['element_scaled_ratio']>1.0)
    over_tensor=sum(1 for v in samples.values() for r in v['rows'] if r['tensor_scaled_ratio']>1.0)
    harness=max((r['reimplemented32_vs_fixture'] for v in samples.values() for r in v['rows']),default=0.0)
    # Join the native report's largest deviation in each tensor with the float64 gradient.
    joined=[];closer=0
    for name,v in report['parameter_gradients'].items():
        w=v.get('worst_sample')
        if not w or name not in samples: continue
        ref=float(w['reference']);rust=float(w['actual']);idx=int(w['index'])
        b=float(results['ref64'][name].flatten()[idx])
        allowance=3e-5+1e-4*samples[name]['max_abs']
        if abs(rust-b)<=abs(ref-b): closer+=1
        joined.append(dict(label=name,index=idx,rust=rust,reference_f32=ref,reference_f64=b,
                           rust_vs_reference_f32=abs(rust-ref),rust_vs_reference_f64=abs(rust-b),
                           reference_f32_vs_f64=abs(ref-b),reference_absolute=abs(ref),
                           allowance=allowance,rust_ratio=abs(rust-ref)/allowance,
                           reference_ratio=abs(ref-b)/allowance))
    return {'note':('reference_f32_vs_f64 is the reference float32 gradient error against the '
                    'exact float64 gradient of the same loss. If that error already breaks the '
                    'criterion, the criterion sits below the reference\'s own arithmetic noise. '
                    'rust_* joins the native report\'s largest deviation in each tensor.'),
            'samples_compared':total,
            'harness_reimplemented32_vs_fixture_max_absolute':harness,
            'reference_f32_vs_f64_max_absolute':
                max((r['reference_f32_vs_f64'] for v in samples.values() for r in v['rows']),default=0.0),
            'reference_element_scaled':{'allowance':'3e-5+2e-5*|g|','over':over_element,
                                        'worst':element_scaled},
            'reference_tensor_max_scaled':{'allowance':'3e-5+1e-4*max|g| of the same tensor',
                                           'over':over_tensor,'worst':max_scaled},
            'native':{'tensors_joined':len(joined),
                      'native_at_least_as_close_to_float64':closer,
                      'max_rust_vs_reference_f32':
                          max((r['rust_vs_reference_f32'] for r in joined),default=0.0),
                      'max_rust_vs_reference_f64':
                          max((r['rust_vs_reference_f64'] for r in joined),default=0.0),
                      'max_reference_f32_vs_f64':
                          max((r['reference_f32_vs_f64'] for r in joined),default=0.0),
                      'samples':joined}}

def diagnose(args):
    torch.set_num_threads(2)
    root=args.diagnose
    def load(name):
        with open(os.path.join(root,name)) as f: return json.load(f)
    body=load('body16.json'); top=load('top12.json')
    for name in ('body2.json','body4.json'):
        assert load(name)['input']==body['input'], name+' input differs from body16'
    assert load('top1.json')['input']==top['input'], 'top1 input differs from top12'
    assert body['model_sha256']==top['model_sha256']==C.MODEL_SHA
    m=R.Mirage(args.checkpoint)
    side=body['canvas']//32
    mu=torch.tensor(body['mask'],dtype=torch.float32).reshape(1,1,side,side)
    xb=torch.tensor(body['input'],dtype=torch.float32).reshape(body['input_shape'])
    T=top['input_shape'][1]; n=T-4
    valid=torch.tensor(top['valid'])>0.5
    rows=torch.arange(n)//side; cols=torch.arange(n)%side
    xt0=torch.tensor(top['input'],dtype=torch.float32).reshape(top['input_shape'])
    def params(prefix,count,dt):
        out={k:v.detach().to(dt) for k,v in m.p.items()
             if k.startswith(prefix) and int(k.split('_')[1].split('/')[0])<count}
        return out
    assert len(params('body_',16,torch.float32))==16*13
    assert len(params('top_',12,torch.float32))==12*15
    fixtures={('body',2):load('body2.json'),('body',4):load('body4.json'),
              ('body',16):body,('top',1):load('top1.json'),('top',12):top}
    depths={'body':(2,4,16),'top':(1,12)}
    w32=walsh_matrix(torch.float32); w64=walsh_matrix(torch.float64)
    identity=float((w32.double()-w64).abs().max())
    identity_vs_reference=float((w32-R.walsh_sequency(D_MODEL)).abs().max())
    cases={}
    with torch.no_grad():
        for kind in ('body','top'):
            runs={}
            for dt,dense,label in ((torch.float32,False,'reimpl32'),
                                   (torch.float32,True,'reimpl32_dense'),
                                   (torch.float64,False,'ref64'),
                                   (torch.float64,True,'ref64_dense')):
                p=params('body_' if kind=='body' else 'top_',16 if kind=='body' else 12,dt)
                if kind=='body':
                    p['__mask__']=mu.to(dt); start=xb.to(dt)
                    runs[label]=chain('body',p,w32 if dt==torch.float32 else w64,start,depths['body'],dense)
                else:
                    start=xt0.to(dt)
                    runs[label]=chain('top',p,w32 if dt==torch.float32 else w64,start,depths['top'],
                                      dense,valid=valid,rows=rows,cols=cols,n=n)
            for depth in depths[kind]:
                key=f'{kind}{depth}'
                fx=torch.tensor(fixtures[(kind,depth)]['output'],dtype=torch.float32).reshape(
                    fixtures[(kind,depth)]['output_shape'])
                ref64=runs['ref64'][depth].to(torch.float32)
                reimpl32=runs['reimpl32'][depth]
                dense32=runs['reimpl32_dense'][depth]
                dense64=runs['ref64_dense'][depth]
                entry={
                    'fixture':f'{kind}{depth}.json',
                    'elements':int(fx.numel()),
                    'output_max_absolute':float(fx.abs().max()),
                    'output_l2':float(fx.double().pow(2).sum().sqrt()),
                    'reimplemented_f32_vs_fixture':_stats(reimpl32,fx),
                    'fixture_vs_ref64':_stats(fx,ref64),
                    'dense32_vs_fixture':_stats(dense32,fx),
                    'dense32_vs_ref64':_stats(dense32,ref64),
                    'dense64_vs_ref64':_stats(dense64,runs['ref64'][depth]),
                }
                entry['ref64']=runs['ref64'][depth].flatten().tolist()
                cases[key]=entry
    payload={
        'schema_version':1,
        'reference_sha256':C.REF_SHA,
        'reference_revision':'3d7967510c10fcdbca48a6ab325287ce3307d9fb',
        'model_sha256':C.MODEL_SHA,
        'torch_version':torch.__version__,
        'torch_threads':2,
        'note':('ref64 is an independent float64 execution of the same mathematics. '
                'fixture_vs_ref64 is the reference float32 execution error against the exact '
                'answer; dense32_vs_fixture is a semantically neutral summation-order '
                'perturbation of the reference float32 execution.'),
        'walsh_matrix':{'f32_vs_f64_max_absolute':identity,
                        'f32_vs_reference_walsh_sequency_max_absolute':identity_vs_reference},
        'cases':cases,
    }
    if args.diag_report:
        report=json.load(open(args.diag_report))
        # The parity report's own worst elements, joined with the float64 answer.
        key=f"{report['kind']}{report['depth']}"
        if key in cases:
            arr=cases[key]['ref64']
            joined=[]
            for e in report.get('forward_worst_elements',[]):
                i=e['index']; rust=e['actual']; ref32=e['reference']; ref64=arr[i]
                joined.append(dict(index=i,rust_actual=rust,reference_f32=ref32,reference_f64=ref64,
                                   rust_vs_reference_f32=abs(rust-ref32),
                                   rust_vs_reference_f64=abs(rust-ref64),
                                   reference_f32_vs_f64=abs(ref32-ref64),
                                   reference_absolute_f32=abs(ref32),
                                   reference_absolute_f64=abs(ref64)))
            payload['parity_report']={'path':os.path.abspath(args.diag_report),'case':key,
                                      'forward_max_absolute':report['forward_max_absolute'],
                                      'forward_scaled_error_diagnostic':
                                          report['forward_scaled_error_diagnostic'],
                                      'reference_output_max_absolute':
                                          report['reference_output_max_absolute'],
                                      'worst_elements':joined}
        if report['kind']=='top':
            with torch.enable_grad():
                payload['gradients']=gradient_diagnosis(top,xt0,valid,rows,cols,n,m,report)
    with open(args.diag_out,'x',encoding='utf-8') as f: json.dump(payload,f)
    print(args.diag_out,os.path.getsize(args.diag_out),flush=True)
    for key,entry in cases.items():
        print(key,'fixture_vs_ref64_max',entry['fixture_vs_ref64']['max_absolute'],
              'dense32_vs_fixture_max',entry['dense32_vs_fixture']['max_absolute'],
              'dense64_vs_ref64_max',entry['dense64_vs_ref64']['max_absolute'],flush=True)

def main():
    global R, FIXTURE_DIR
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',required=True,help='verified Oasis reference.py path')
    ap.add_argument('--checkpoint',required=True,help='verified FP32 checkpoint path')
    ap.add_argument('--out',required=True,help='fresh output directory; must not exist')
    ap.add_argument('--stage-input',choices=['random','stem','fixture'],default='stem')
    ap.add_argument('--walsh',choices=['sequency','natural'],default='sequency')
    ap.add_argument('--only',default='body2,body4,body16,top1,top12,encoder64,encoder512-forward')
    ap.add_argument('--fixture-dir',help='explicit directory of existing fixtures for --stage-input fixture')
    ap.add_argument('--fixture-dir-digest',help='reviewed directory digest for --fixture-dir')
    ap.add_argument('--diagnose',default='',metavar='FIXTURE_DIR',
                    help='re-execute the staged chains in float64 and write the diagnosis JSON')
    ap.add_argument('--diagnose-digest',help='reviewed directory digest for --diagnose')
    ap.add_argument('--diag-out',help='fresh diagnosis JSON output path')
    ap.add_argument('--diag-report',default='',metavar='PARITY_REPORT',
                    help='native parity report to join with the float64 answer')
    ap.add_argument('--diag-report-sha256',help='reviewed SHA-256 for --diag-report')
    args=ap.parse_args()
    verify_checkpoint(args.checkpoint)
    if args.fixture_dir:
        if not args.fixture_dir_digest:
            raise SystemExit('--fixture-dir requires --fixture-dir-digest')
        if directory_digest(args.fixture_dir)!=args.fixture_dir_digest:
            raise SystemExit('fixture directory digest differs')
        FIXTURE_DIR=args.fixture_dir
    if args.stage_input=='fixture' and not FIXTURE_DIR:
        raise SystemExit('--stage-input fixture requires --fixture-dir')
    if args.diagnose:
        if not args.diagnose_digest:
            raise SystemExit('--diagnose requires --diagnose-digest')
        if directory_digest(args.diagnose)!=args.diagnose_digest:
            raise SystemExit('diagnose directory digest differs')
        if not args.diag_out:
            raise SystemExit('--diagnose requires --diag-out')
        require_absent(args.diag_out,'--diag-out')
        if args.diag_report:
            if not args.diag_report_sha256:
                raise SystemExit('--diag-report requires --diag-report-sha256')
            verify_input_file('--diag-report',args.diag_report,args.diag_report_sha256)
    torch.set_num_threads(2);torch.manual_seed(20261114)
    C.configure(args.reference,args.checkpoint)
    R=C.R
    R.OPTS['walsh']=args.walsh
    if args.diagnose:
        return diagnose(args)
    out_dir=require_absent(args.out,'--out')
    if not out_dir.parent.is_dir():
        raise SystemExit(f"output parent directory does not exist: {out_dir.parent}")
    out_dir.mkdir(parents=False,exist_ok=False)
    m=R.Mirage(args.checkpoint)
    names=[n for n in m.p if n.startswith(('stem/','body_','top_','level_norm_')) or n in ['registers','level_gates','enc_norm/scale']]
    for name in names:m.p[name]=m.p[name].detach().requires_grad_(True)
    for case in args.only.split(','):
        canvas=512 if '512' in case else 64
        side=canvas//32;n=side*side;valid_h=canvas-9;valid_w=canvas-35 if canvas>64 else canvas-33
        ms={s:C.mask(s,dict(h=valid_h,w=valid_w),[1,1,canvas//s,canvas//s]) for s in (2,4,8,16,32)}
        m32=ms[32];valid=torch.cat([m32.flatten().bool(),torch.ones(4,dtype=torch.bool)])
        # Same random inputs for each stage; no unknown image rights.
        gen=torch.Generator().manual_seed(20261114)
        image=torch.randn(1,3,canvas,canvas,generator=gen)
        body_input=torch.randn(1,512,side,side,generator=gen)
        top_input=torch.randn(1,n+4,512,generator=gen)
        if args.stage_input=='stem' and (case.startswith('body') or case.startswith('top')):
            with torch.no_grad():
                body_input=torch.nn.functional.silu(C.stem_stack(m,image,{},ms,m.p)[-1])
                if case.startswith('top'):
                    t=body_input
                    for i in range(16):t=m.body_block(t,i,m32)
                    top_input=torch.cat([t.flatten(2).transpose(1,2),m.p['registers'][None]],1)
        elif args.stage_input=='fixture' and (case.startswith('body') or case.startswith('top')):
            # Reuse the existing fixture's input verbatim: a negative control then differs from
            # the real fixture in exactly one semantic switch, not in its input.
            with open(os.path.join(FIXTURE_DIR,f'{case}.json')) as f:
                previous=json.load(f)
            reused=torch.tensor(previous['input'],dtype=torch.float32).reshape(previous['input_shape'])
            if case.startswith('top'):top_input=reused
            else:body_input=reused

        fwd_only=case.endswith('-forward')
        if case.startswith('body'):x=body_input.requires_grad_(True);depth=int(case[4:]);kind='body';selected=[k for k in names if any(k.startswith(f'body_{i}/') for i in range(depth))]
        elif case.startswith('top'):x=top_input.requires_grad_(True);depth=int(case[3:]);kind='top';selected=[k for k in names if any(k.startswith(f'top_{i}/') for i in range(depth))]
        else:x=image.requires_grad_(True);depth=12;kind='encoder';selected=names
        # Preserve projection widths and arithmetic. Only the image/register boundary changes.
        src=textwrap.dedent(inspect.getsource(R.Mirage.top_block))
        if n!=256: src=src.replace(':256',f':{n}').replace('256:',f'{n}:')
        ns=R.__dict__.copy();exec(src,ns);top=ns['top_block']
        with torch.set_grad_enabled(not fwd_only):
            if kind=='body':
                y=x
                for i in range(depth):y=m.body_block(y,i,m32)
            elif kind=='top':
                y=x
                for i in range(depth):y=top(m,y,i,valid,torch.arange(n)//side,torch.arange(n)%side)
            else:
                y=torch.nn.functional.silu(C.stem_stack(m,x,{},ms,m.p)[-1])
                for i in range(16):y=m.body_block(y,i,m32)
                y=torch.cat([y.flatten(2).transpose(1,2),m.p['registers'][None]],1)
                levels=[y]
                for i in range(12):y=top(m,y,i,valid,torch.arange(n)//side,torch.arange(n)%side);levels.append(y)
                y=R.zc_norm(levels[-1][:,:n],m.p['enc_norm/scale'])
                for i in range(12):y=y+m.p['level_gates'][i]*R.zc_norm(levels[i][:,:n],m.p[f'level_norm_{i}/scale'])
                y=y*m32.flatten()[None,:,None]
            target=torch.linspace(-1,1,y.numel()).reshape(y.shape)
            loss=(y*target).mean()
        payload=dict(stage_input=args.stage_input,schema_version=1,kind=kind,depth=depth,canvas=canvas,valid_height=valid_h,valid_width=valid_w,model_sha256=C.MODEL_SHA,reference_sha256=C.REF_SHA,reference_revision='3d7967510c10fcdbca48a6ab325287ce3307d9fb',input_shape=list(x.shape),input=C.flat(x),output_shape=list(y.shape),output=C.flat(y),loss=float(loss.detach()),forward_only=fwd_only,mask=C.flat(m32),valid=C.flat(valid.float()))
        if args.walsh!='sequency':payload['walsh']=args.walsh
        if not fwd_only:
            grads=torch.autograd.grad(loss,[x]+[m.p[k] for k in selected])
            payload['input_gradient']=C.flat(grads[0]);payload['gradients']={k:summary(g) for k,g in zip(selected,grads[1:])}
        name=case if args.walsh=='sequency' else f'{case}-{args.walsh}-walsh'
        path=os.path.join(str(out_dir),f'{name}.json')
        with open(path,'x') as f:json.dump(payload,f)
        print(path,os.path.getsize(path),flush=True)
        del y,loss,x
if __name__=='__main__':main()
