#!/usr/bin/env python3
"""Export the FP32 Mirage reader at [1,3,48,320] to standard ONNX operators.

This is a static reader graph, not an ONNX compiler. Activation quantization is
unsupported. Every original reader tensor receives an independent byte digest.
Run after the existing encoder/neck exporter, using the same composed model.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from safetensors import safe_open


def export(model, directory):
    with model.open('rb') as handle:model_sha=hashlib.file_digest(handle,'sha256').hexdigest()
    encoder=json.loads((directory/'manifest.json').read_text())
    if encoder['checkpoint']['sha256']!=model_sha:raise ValueError('reader and encoder checkpoint composition mismatch')
    with safe_open(str(model),framework='numpy') as archive:
        tensors={name:archive.get_tensor(name) for name in archive.keys() if name.startswith('reader/')}
    if len(tensors)!=30 or any(t.dtype!=np.float32 for t in tensors.values()):raise ValueError('reader requires exactly 30 FP32 tensors')
    nodes=[];initializers=[];serial=0
    def const(value,name=None):
        nonlocal serial
        serial+=1; name=name or f'constant_{serial}'
        initializers.append(nh.from_array(np.asarray(value),name));return name
    def op(kind,*inputs,**attrs):
        nonlocal serial
        serial+=1;name=f'{kind}_{serial}';nodes.append(h.make_node(kind,list(inputs),[name],**attrs));return name
    def weight(name,transform=lambda a:a):return const(transform(tensors['reader/'+name]).astype(np.float32),'reader/'+name)
    def silu(x):return op('Mul',x,op('Sigmoid',x))
    epsilon=const(np.float32(1e-6))
    def norm(x,name,axis,rank):
        gain=tensors['reader/'+name]+np.float32(1)
        shape=[1]*rank;shape[axis]=len(gain)
        rms=op('Sqrt',op('Add',op('ReduceMean',op('Mul',x,x),axes=[axis],keepdims=1),epsilon))
        return op('Mul',op('Div',x,rms),const(gain.reshape(shape).astype(np.float32),'reader/'+name))
    def project(x,name):return op('MatMul',x,weight(name))
    g=op('Conv','image',weight('w0',lambda a:a.transpose(3,2,0,1)),pads=[1]*4,strides=[2,2])
    g=norm(g,'stage_norm_0/scale',1,4)
    for i,stride in enumerate([[2,2],[2,1],[2,1]]):
        channels=tensors[f'reader/dw_{i}'].shape[3]
        y=op('Conv',silu(g),weight(f'dw_{i}',lambda a:a.transpose(3,2,0,1)),pads=[1]*4,strides=stride,group=channels)
        y=op('Transpose',y,perm=[0,2,3,1]);y=project(y,f'pw_{i}/kernel');g=op('Transpose',y,perm=[0,3,1,2]);g=norm(g,f'stage_norm_{i+1}/scale',1,4)
    z=op('Transpose',op('ReduceMean',silu(g),axes=[2],keepdims=0),perm=[0,2,1])
    for i in range(4):
        y=norm(z,f'norm_{i}/scale',2,3)
        y=op('Transpose',y,perm=[0,2,1])
        y=op('Conv',y,weight(f'mix_{i}',lambda a:a[0,:,0,:].T[:,None,:]),pads=[2,2],strides=[1],group=384)
        y=project(op('Transpose',y,perm=[0,2,1]),f'up_{i}/kernel')
        value=f'value_{i}';gate=f'gate_{i}';nodes.append(h.make_node('Split',[y,const(np.array([384,384],np.int64))],[value,gate],axis=2))
        z=op('Add',z,project(op('Mul',value,silu(gate)),f'down_{i}/kernel'))
    logits=op('Add',project(norm(z,'final_norm/scale',2,3),'out/kernel'),weight('out/bias'))
    nodes.append(h.make_node('Identity',[logits],['logits']))
    graph=h.make_graph(nodes,'Mirage FP32 reader',[h.make_tensor_value_info('image',T.FLOAT,[1,3,48,320])],[h.make_tensor_value_info('logits',T.FLOAT,[1,80,307])],initializers)
    result=h.make_model(graph,opset_imports=[h.make_opsetid('',17)],producer_name='Paramend static OCR reader exporter',ir_version=8)
    onnx.checker.check_model(result);onnx.save(result,str(directory/'reader.onnx'))
    manifest=dict(schema_version=1,model_sha256=model_sha,reader_onnx_sha256=hashlib.sha256((directory/'reader.onnx').read_bytes()).hexdigest(),reader_tensors={name:hashlib.sha256(value.tobytes()).hexdigest() for name,value in tensors.items() if name.startswith('reader/')},input_shape=[1,3,48,320],output_shape=[1,80,307],activation_quantization=False)
    (directory/'reader-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    charset=model.parent/'charset.txt'
    if not charset.is_file():raise ValueError('export requires a native OCR package with charset.txt beside model.safetensors')
    shutil.copyfile(charset,directory/'charset.txt')
    for name in ['infer.py','infer_ocr.py']:
        shutil.copyfile(Path(__file__).parent/name,directory/name)
    native=model.parent/'manifest.json'
    if native.is_file():shutil.copyfile(native,directory/'native-composition.json')
    hashes=json.loads((directory/'hashes.json').read_text())
    entries=[]
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.name not in ['hashes.json','verification.json'] and 'negative-control' not in path.relative_to(directory).parts:
            data=path.read_bytes();entries.append(dict(file=path.relative_to(directory).as_posix(),bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    hashes['files']=entries
    hashes['package_digest']=hashlib.sha256(''.join(f"{e['sha256']}  {e['file']}\n" for e in entries).encode()).hexdigest()
    (directory/'hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('package',type=Path);a=p.parse_args();export(a.model,a.package)
