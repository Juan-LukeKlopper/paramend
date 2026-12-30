#!/usr/bin/env python3
"""Original-format selected-record composition and historical FP16 scale control.

Checks record identity against the original checkpoint. Preserves every other
byte, metadata, codebook and payload. This command alone makes no end-to-end specialist claim.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def compose_records(a,data,source,adapted):
    """Patch declared logical slices; preserve every unselected byte, including shared records."""
    import importlib.util,sys
    import numpy as np
    import torch
    sha=lambda b:hashlib.sha256(b).hexdigest()
    root=Path(__file__).resolve().parents[1]
    training=None;declared={}
    if getattr(a,'cq_receipt',None):
        receipt=json.loads(Path(a.cq_receipt).read_text());training=receipt['cq_training']
        assert training['origin_archive_sha256']==sha(data),'CQ training archive differs'
        assert training['mode'] in ['compact_init','exact_forward','compact_exact_forward','scale_only'],'unsupported CQ policy'
        if 'record' in training:
            # Historical single-record (708) receipt.
            assert training['record']==708 and training['logical_name']=='top_11/self_attn/k_proj/kernel','unsupported CQ training record'
            payload=bytes.fromhex(training['payload_hex'])
            assert sha(payload)==training['payload_sha256'],'CQ training payload hash differs'
            assert training['logical_name'] in adapted,'CQ training group absent from selection'
            declared={708:dict(payload=payload,logical_name=training['logical_name'],mode=training['mode'])}
        else:
            # Declared-record receipt: one exact trained payload per declared record.
            assert training['declared_records'],'declared CQ receipt is empty'
            for row in training['declared_records']:
                payload=bytes.fromhex(row['payload_hex'])
                assert sha(payload)==row['payload_sha256'],('declared CQ payload hash differs',row['record'])
                declared[row['record']]=dict(payload=payload,logical_name=row['logical_name'],mode=training['mode'])
    record_708_receipt={r:v for r,v in declared.items() if r==708}
    training=record_708_receipt.get(708) or (training if training and 'record' in training else None)
    bindings=json.loads((root/'crates/paramend/src/compact/visual_records.json').read_text())
    bindings['embedding/embedding']=dict(record=0,shape=[8299,512],transpose=False)
    # Decoder final normalization is consumed directly from original FP16
    # record236 by compact/session.rs. Keep this selected float ownership
    # separate from the CQ transform plan and the visual record map.
    bindings['stack/final_norm/scale']=dict(record=236,shape=[512],transpose=False)
    plan=json.loads((root/'crates/paramend/src/compact/cq_records.json').read_text())
    assert adapted,'empty selected weights'
    rebuilt=bytearray(data);table=196+4*struct.unpack_from('<I',data,8)[0]
    rows=[];changed=set();ownership=set();permitted=np.zeros(len(data),dtype=bool);r=None;quantizer=None;cross_implementation_norms=[]
    for logical in sorted(adapted):
        parts=logical.rsplit('@',1);name=parts[0];layer=None
        if len(parts)==2:
            assert parts[1].isdigit() and name.startswith('stack/'),'invalid logical layer'
            layer=int(parts[1]);assert 0<=layer<8 and source[name].shape[0]==8,'invalid stacked extent'
        assert name in source,'unknown original tensor'
        original=source[name] if layer is None else source[name][layer]
        values=adapted[logical]
        assert values.dtype==np.float32 and values.shape==original.shape and np.isfinite(values).all(),'invalid selected shape/values'
        cq=[b for b in plan if b['name']==name]
        if cq:
            items=[b for b in cq if layer is None or b['layer']==layer or b['how']=='T_per_layer']
            assert items,'unmapped logical layer'
            if layer is None:
                items=[dict(b,part_layer=l) for b in items for l in (range(8) if b['how']=='T_per_layer' else [None])]
        else:
            assert layer is None and name in bindings,'unsupported selected tensor'
            items=[dict(entry=bindings[name]['record'],layer=None,how='float')]
        for b in items:
            record=b['entry'];at=table+44*record;dtype=data[at];rank=data[at+1]
            shape=list(struct.unpack_from('<4I',data,at+4)[:rank]);offset,n=struct.unpack_from('<QQ',data,at+20)
            old=data[offset:offset+n];first=0
            if b['how']=='T_per_layer':
                assert len(shape)==2 and shape[0]%8==0 and source[name].shape==(8,shape[1],shape[0]//8),'shared mapping differs'
                actual_layer=layer if layer is not None else b['part_layer']
                first=actual_layer*(shape[0]//8)
                matrix=(values if layer is not None else values[actual_layer]).T
                before=(original if layer is not None else original[actual_layer]).T
            else:
                value=values[b['layer']] if layer is None and b['layer'] is not None else values
                initial=original[b['layer']] if layer is None and b['layer'] is not None else original
                if b['how']=='T':matrix=value.T;before=initial.T
                elif b['how'] in ['reshape','float']:matrix=value.reshape(shape);before=initial.reshape(shape)
                else:raise ValueError('unsupported transform')
            count=matrix.shape[0] if dtype==3 else 1
            assert not any((record,i) in ownership for i in range(first,first+count)),'overlapping logical record ownership'
            ownership.update((record,i) for i in range(first,first+count))
            unchanged=np.array_equal(matrix.view(np.uint32),before.view(np.uint32)) and not (dtype==3 and getattr(a,'requantize_selected',False))
            if dtype in [1,2]:
                assert b['how']=='float' and list(values.shape)==bindings[name]['shape']
                if name=='stack/final_norm/scale':
                    assert record==236 and dtype==1 and shape==[512] and n==1024,'decoder final normalization record differs'
                    assert before.astype('<f2').tobytes()==old,'decoder final normalization origin differs'
                rounded=matrix.astype('<f2' if dtype==1 else '<f4');assert np.isfinite(rounded).all(),'float overflow'
                blob=old if unchanged else rounded.tobytes();assert len(blob)==n
                rebuilt[offset:offset+n]=blob;permitted[offset:offset+n]=True;method='original float rounding' if not unchanged else 'unchanged latent: retain original bytes'
            else:
                assert dtype==3 and len(shape)==2 and matrix.shape[1]==shape[1] and first+count<=shape[0]
                group,bits=struct.unpack_from('<II',data,at+36);assert group==128 and bits in [2,4]
                if r is None:
                    assert a.reference and sha(Path(a.reference).read_bytes())=='ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62','pinned quantizer source required'
                    spec=importlib.util.spec_from_file_location('compose_oasis',a.reference);r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)
                    torch.set_num_threads(1)
                    # Reconcile maintained identities with the independent pinned executable.
                    assert plan==r.cq_plan(),'maintained CQ mapping differs from pinned plan'
                    arc=r.Archive(a.archive);quantizer=r.Quantizer(arc.codebook,'cpu')
                padded=(shape[1]+127)//128*128;row_codes=padded*bits//8;row_scales=2*(padded//128);all_codes=shape[0]*row_codes
                ranges=[(offset+first*row_codes,count*row_codes),(offset+all_codes+first*row_scales,count*row_scales)]
                receipt=declared.get(record) if first==0 and count==shape[0] else None
                if receipt is not None and name!=receipt['logical_name']:
                    raise AssertionError(('declared CQ payload ownership differs',record,name,receipt['logical_name']))
                # A declared payload is authoritative even when the composed decoded matrix
                # matches the original bitwise: the zero-update control's claim is that its
                # payload IS the original, and only writing it proves that. Re-encoding an
                # unchanged decoded matrix would silently move codes and FP16 norms instead.
                if receipt is not None:
                    blob=receipt['payload']
                    assert len(blob)==count*(row_codes+row_scales),('declared CQ payload extent differs',record)
                    # Bind the payload to the supplied matrix with a check that matches the
                    # declared mode. The two modes make different claims and a single test
                    # cannot express both:
                    #
                    #   scale_only          the codes are the original codes and only the
                    #                       FP16 group norms moved, so the payload decodes
                    #                       close to the composed matrix AND its code bytes
                    #                       equal the original record's.
                    #   compact_init        the payload is a fresh quantisation of the latent
                    #   compact_exact_forward  initialisation, so it must equal the pinned
                    #                       codec's own re-quantisation of the composed matrix
                    #                       byte for byte.
                    #
                    # An earlier version applied the scale_only value test to every mode,
                    # which rejects a correct compact_exact_forward payload because a fresh
                    # quantisation is lossy relative to the master by construction.
                    if receipt['mode']=='scale_only':
                        check=r.Archive(a.archive);copy=bytearray(check.data);copy[offset:offset+n]=blob;check.data=bytes(copy)
                        expected=check.array(record).astype(np.float32)
                        scale=float(np.max(np.abs(expected))) if expected.size else 0.0
                        delta=float(np.max(np.abs(expected-matrix))) if expected.size else 0.0
                        assert delta<=3e-6*scale+1e-6,('declared scale-only values/payload differ',record,delta,scale)
                        assert blob[:count*row_codes]==old[:count*row_codes],'scale-only codes changed'
                    else:
                        # A quantising arm stores a fresh quantisation of the composed master.
                        # Three facts are checked, and they are NOT the same fact:
                        #
                        #   1. orientation  -- the payload is the codec applied to the STORED
                        #      matrix (`matrix`, already stored order for `how == 'T'`), not the
                        #      logical one. Checking the wrong orientation was the first version
                        #      of this test and it rejected every correct transposed record.
                        #   2. codes        -- the discrete code bits must match exactly. They are
                        #      the part of the payload a quantiser decides, and they carry the
                        #      bulk of the bytes.
                        #   3. norms        -- the FP16 group norms are the square root of an f32
                        #      sum over 128 products. Rust and Torch accumulate that sum in a
                        #      different order, so a norm sitting within one ulp of an FP16
                        #      boundary can round the other way. Byte equality across two
                        #      implementations is therefore the wrong requirement; the right one
                        #      is that no norm moved by more than a small relative amount, and
                        #      every moved norm is reported rather than tolerated silently.
                        got=r.cq_blob_from_latent(torch.tensor(matrix.copy()),bits,quantizer)
                        assert got[:count*row_codes]==blob[:count*row_codes],('declared quantised codes are not the codec codes of the composed stored matrix',record)
                        mine=np.frombuffer(blob,dtype='<f2',offset=count*row_codes)
                        theirs=np.frombuffer(got,dtype='<f2',offset=count*row_codes)
                        delta=np.abs(mine.astype(np.float64)-theirs.astype(np.float64))
                        rel=delta/np.maximum(np.abs(mine.astype(np.float64)),1e-30)
                        moved=int(np.count_nonzero(rel>0))
                        worst=float(rel.max()) if rel.size else 0.0
                        assert worst<=1e-3,('declared quantised norms differ beyond one FP16 ulp',record,worst,moved)
                        cross_implementation_norms.append({'record':record,'norms':int(mine.size),'norms_differing':moved,'worst_relative':worst})
                    scales=np.frombuffer(blob,dtype='<f2',offset=count*row_codes);assert np.isfinite(scales).all(),'CQ scale overflow'
                    cut=count*row_codes;rebuilt[ranges[0][0]:ranges[0][0]+ranges[0][1]]=blob[:cut];rebuilt[ranges[1][0]:ranges[1][0]+ranges[1][1]]=blob[cut:]
                elif not unchanged:
                    blob=r.cq_blob_from_latent(torch.tensor(matrix.copy()),bits,quantizer)
                    scales=np.frombuffer(blob,dtype='<f2',offset=count*row_codes);assert np.isfinite(scales).all(),'CQ scale overflow'
                    assert len(blob)==count*(row_codes+row_scales),'CQ replacement extent differs'
                    cut=count*row_codes;rebuilt[ranges[0][0]:ranges[0][0]+ranges[0][1]]=blob[:cut];rebuilt[ranges[1][0]:ranges[1][0]+ranges[1][1]]=blob[cut:]
                for off,extent in ranges:permitted[off:off+extent]=True
                method=('exact declared training payload; codes and FP16 norms as the training forward produced them' if receipt is not None else
                        ('unchanged latent: retain original bytes' if unchanged else 'pinned stock CQ; original codebook/H128/LSB/FP16 norms; declared row slice only'))
            blob=bytes(rebuilt[offset:offset+n])
            if blob!=old:changed.add(record)
            rows.append(dict(tensor=name,logical_tensor=logical,layer=layer,record=record,dtype=dtype,shape=shape,row_first=first,row_count=count,bytes=n,method=method,old_payload_sha256=sha(old),new_payload_sha256=sha(blob),changed_bytes=sum(x!=y for x,y in zip(old,blob)),latent_update_l2=float(np.linalg.norm(matrix.astype(float)-before.astype(float)))))
    for row in rows:
        off,n=struct.unpack_from('<QQ',data,table+44*row['record']+20)
        row['new_payload_sha256']=sha(rebuilt[off:off+n])
        row['changed_bytes']=sum(x!=y for x,y in zip(data[off:off+n],rebuilt[off:off+n]))
    aa=np.frombuffer(data,dtype=np.uint8);bb=np.frombuffer(rebuilt,dtype=np.uint8);assert np.array_equal(aa[~permitted],bb[~permitted]),'undeclared modification'
    patched={row['record'] for row in rows if row['method'].startswith('exact declared')}
    missing=sorted(set(declared)-patched)
    assert not missing,('declared CQ payload was never written',missing)
    with Path(a.output).open('xb') as f:f.write(rebuilt)
    result=dict(exporter_sha256=sha(Path(__file__).read_bytes()),schema_version=1,origin_archive=str(Path(a.archive).resolve()),origin_archive_sha256=sha(data),adapted_archive_sha256=sha(rebuilt),selected_sha256=sha(Path(a.selected).read_bytes()),bytes=len(rebuilt),changed_records=sorted(changed),replacements=rows,untouched_bytes_verified=int((~permitted).sum()),reference_sha256=sha(Path(a.reference).read_bytes()) if r else None,requantize_unchanged_cq=getattr(a,'requantize_selected',False),cross_implementation_norms=cross_implementation_norms,mapping_sha256=sha((root/'crates/paramend/src/compact/cq_records.json').read_bytes()),scope='original-format composition; visual/reader/memory/tied and mapped CQ decoder layers; shared mHC slices patched without touching other layers; task quality and runtime interoperability are separate gates')
    with Path(a.report).open('x') as f:json.dump(result,f,indent=2)

def verify_codec(a):
    """Independent NumPy H128, norm, midpoint and LSB oracle for pinned stock CQ."""
    import importlib.util,sys
    import numpy as np
    import torch
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(a.archive)=='4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237'
    assert a.reference and sha(a.reference)=='ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62'
    assert not Path(a.report).exists(),'refusing to overwrite codec evidence'
    spec=importlib.util.spec_from_file_location('codec_oasis',a.reference);r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r);torch.set_num_threads(1)
    arc=r.Archive(a.archive);quantizer=r.Quantizer(arc.codebook,'cpu');cases=[]
    # Sylvester matrix from independent parity of integer indices, not upstream hadamard().
    h=np.array([[(-1 if (i&j).bit_count()%2 else 1)/np.sqrt(128) for j in range(128)] for i in range(128)],dtype=np.float32)
    def oracle(x,bits):
        rows,cols=x.shape;padded=(cols+127)//128*128
        rot=np.pad(x,((0,0),(0,padded-cols))).reshape(rows,-1,128)@h
        norms=np.sqrt(np.sum(rot*rot,axis=-1,dtype=np.float32)).astype(np.float32)
        cb=np.asarray(arc.codebook[0:4] if bits==2 else arc.codebook[12:28],np.float32);mid=(cb[:-1]+cb[1:])/np.float32(2)
        assert np.isfinite(x).all() and np.all(mid[1:]>mid[:-1])
        code=np.searchsorted(mid,rot/np.maximum(norms[...,None],np.float32(1e-30)),side='left').astype(np.uint8).reshape(-1)
        packed=np.zeros(code.size*bits//8,np.uint8)
        for i,c in enumerate(code):packed[i*bits//8]|=int(c)<<((i*bits)%8)
        return packed.tobytes()+norms.astype('<f2').tobytes()
    x=np.zeros((3,130),np.float32);x[1,0]=1;x[2,129]=-2
    matrices=[('zero_impulses_padding',x),('bounded_random',np.random.default_rng(220022).normal(0,.03,(5,129)).astype(np.float32))]
    if a.selected:
        from safetensors.numpy import load_file
        plan=json.loads((Path(__file__).resolve().parents[1]/'crates/paramend/src/compact/cq_records.json').read_text())
        for logical,value in load_file(a.selected).items():
            name=logical.rsplit('@',1)[0];items=[p for p in plan if p['name']==name]
            if not items:continue
            assert value.ndim==2 and len(items)==1 and items[0]['how']=='T','selected codec proof supports one non-stacked CQ matrix'
            matrices.append((logical,value.T.copy()))
    for name,matrix in matrices:
        for bits in [2,4]:
            expected=oracle(matrix,bits);actual=r.cq_blob_from_latent(torch.tensor(matrix),bits,quantizer)
            assert actual==expected,(name,bits,'independent codec bytes differ')
            bad=bytearray(actual);bad[0]^=1;assert bytes(bad)!=expected
            cases.append(dict(name=name,bits=bits,shape=list(matrix.shape),bytes=len(actual),sha256=hashlib.sha256(actual).hexdigest(),independent_bytes_exact=True,bit_flip_rejected=True))
    result=dict(schema_version=1,reference_sha256=sha(a.reference),archive_sha256=sha(a.archive),producer_sha256=sha(__file__),cases=cases,scope='independent NumPy codec versus pinned Torch codec; padded/zero/sign/random controls and optional actual selected matrix; does not prove all export mappings or task quality')
    with Path(a.report).open('x') as f:json.dump(result,f,indent=2)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['archive','origin','selected','output','report']:p.add_argument('--'+key,required=key in ['archive','report'])
    p.add_argument('--requantize-selected',action='store_true',help='explicit CQ control: quantize even unchanged latent slices; never changes unselected records')
    p.add_argument('--verify-codec',action='store_true',help='independent stock CQ oracle; optional non-stacked selected matrix')
    p.add_argument('--all-selected',action='store_true',help='compose supported original float/CQ records and mapped stacked CQ slices')
    p.add_argument('--reference',help='pinned Oasis reference.py required for CQ composition')
    p.add_argument('--cq-receipt',help='verified compose-supervision report; retain its exact trained record708 payload')
    p.add_argument('--composed',action='store_true',help='--selected is a full original-shape composed checkpoint; export only tensors whose bits differ from origin')
    a=p.parse_args()
    if a.verify_codec:return verify_codec(a)
    if not all([a.origin,a.selected,a.output]):p.error('--origin, --selected and --output are required for composition')
    for name in [a.output,a.report]:
        if Path(name).exists():raise FileExistsError(name)
    import numpy as np
    from safetensors.numpy import load_file
    sha=lambda b:hashlib.sha256(b).hexdigest()
    data=Path(a.archive).read_bytes()
    assert sha(data)=='4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237'
    assert sha(Path(a.origin).read_bytes())=='6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd'
    source=load_file(a.origin);adapted=load_file(a.selected)
    if a.composed:
        assert a.all_selected,'--composed requires --all-selected'
        assert set(adapted)==set(source),'composed checkpoint tensor inventory differs'
        for name,value in adapted.items():
            assert value.dtype==np.float32 and value.shape==source[name].shape and np.isfinite(value).all(),'composed tensor shape or values differ'
        adapted={name:value for name,value in adapted.items() if not np.array_equal(value.view(np.uint32),source[name].view(np.uint32))}
    if a.all_selected:
        return compose_records(a,data,source,adapted)
    assert set(adapted)=={'enc_norm/scale'} and adapted['enc_norm/scale'].dtype==np.float32,'replacement requires only the audited FP32 scale'
    record=721;table=196+4*struct.unpack_from('<I',data,8)[0];at=table+44*record
    assert data[at]==1 and data[at+1]==1 and struct.unpack_from('<I',data,at+4)[0]==512
    offset,n=struct.unpack_from('<QQ',data,at+20);assert n==1024
    original=np.frombuffer(data,dtype='<f2',count=512,offset=offset)
    assert np.array_equal(original.view(np.uint16),source['enc_norm/scale'].astype('<f2').view(np.uint16))
    values=adapted['enc_norm/scale'];assert values.shape==(512,) and np.isfinite(values).all()
    rounded=values.astype('<f2');assert np.isfinite(rounded).all()
    latent_delta=values.astype(np.float64)-source['enc_norm/scale'].astype(np.float64)
    compact_delta=rounded.astype(np.float64)-original.astype(np.float64)
    delta_norm=float(np.linalg.norm(latent_delta))
    payload=rounded.tobytes();rebuilt=data[:offset]+payload+data[offset+n:]
    assert rebuilt[:offset]==data[:offset] and rebuilt[offset+n:]==data[offset+n:]
    output=Path(a.output);assert not output.exists();
    with output.open('xb') as stream:stream.write(rebuilt)
    result=dict(record=record,tensor='enc_norm/scale',precision='fp16',group_quantization='not applicable to this original FP16 record',origin_archive_sha256=sha(data),adapted_archive_sha256=sha(rebuilt),selected_sha256=sha(Path(a.selected).read_bytes()),bytes=len(rebuilt),unchanged_bytes=len(data)-n,changed_record_bytes=sum(x!=y for x,y in zip(data[offset:offset+n],payload)),fp32_to_fp16_max_absolute=float(np.max(np.abs(values-rounded.astype(np.float32)))),selected_values_changed_by_rounding=int(np.count_nonzero(values.view(np.uint32)!=rounded.astype(np.float32).view(np.uint32))),fp16_scale_bits_changed=int(np.count_nonzero(rounded.view(np.uint16)!=original.view(np.uint16))),latent_update_l2=delta_norm,compact_update_l2=float(np.linalg.norm(compact_delta)),relative_update_rounding_error=float(np.linalg.norm(compact_delta-latent_delta)/delta_norm) if delta_norm else None,scope='only audited encoder final scale replacement; no full compact execution, CQ requantization or end-to-end specialist validation')
    with Path(a.report).open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
