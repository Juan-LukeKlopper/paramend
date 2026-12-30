#!/usr/bin/env python3
"""Check OCR deployment against native crop inputs, logits and full-image output.

Numeric bounds are declared before reading measurements: absolute error <=5e-4,
relative-to-peak <=1e-5, final crop CTC strings identical, box IoU >=0.999.
Controls must reject altered weights, vocabulary, scaling and crop geometry.
"""
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image
import infer_ocr
import verify


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=Path);p.add_argument('probe',type=Path);p.add_argument('image',type=Path);p.add_argument('native',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sessions,charset=infer_ocr.open_ocr(a.package);image=Image.open(a.image).convert('RGB')
    reference=json.loads((a.probe/'reference.json').read_text());rows=[]
    for r in reference:
        i=r['index'];x=np.fromfile(a.probe/f'input-{i}.bin',dtype='<f4').reshape(1,3,48,320);expected=np.fromfile(a.probe/f'logits-{i}.bin',dtype='<f4').reshape(1,80,307)
        b=r['box'];crop=image.crop(tuple(int(v) for v in b));width=max(1,round(48*crop.width/crop.height));strip=np.asarray(crop.resize((width,48),Image.Resampling.BILINEAR));window=np.full((48,320,3),127,np.uint8);window[:,:min(width,320)]=strip[:,:320]
        independent=(window.astype(np.float32)/np.float32(127.5)-np.float32(1)).transpose(2,0,1)[None]
        assert np.array_equal(x,independent),'crop/preprocessing parity failed'
        logits=sessions['reader'].run(None,{'image':independent})[0];error=float(np.max(np.abs(logits-expected)));relative=error/max(float(np.max(np.abs(expected))),1e-30)
        text,_=infer_ocr.read_region(image,b,sessions['reader'],charset)
        assert error<=5e-4 and relative<=1e-5 and text==r['text'],(error,relative,text,r['text'])
        rows.append(dict(index=i,max_absolute=error,relative_to_peak=relative,frame_path_equal=bool(np.array_equal(logits.argmax(-1),expected.argmax(-1))),text=text,exact_input=True))
    native=json.loads(a.native.read_text());independent=infer_ocr.predict(a.package,image,sessions,charset,.3)
    left=native['regions'];right=independent['regions'];assert len(left)==len(right)
    overlaps=[verify.intersection_over_union(x['box_px'],y['box_px']) for x,y in zip(left,right)]
    assert min(overlaps)>=.999 and all(x['text']==y['text'] for x,y in zip(left,right))
    x=np.fromfile(a.probe/'input-0.bin',dtype='<f4').reshape(1,3,48,320)
    graph=onnx.load(str(a.package/'reader.onnx'))
    for initializer in graph.graph.initializer:
        if initializer.name=='reader/out/bias':
            values=numpy_helper.to_array(initializer).copy();values[0]+=1000;initializer.CopyFrom(numpy_helper.from_array(values,initializer.name))
    bad=ort.InferenceSession(graph.SerializeToString(),providers=['CPUExecutionProvider']);altered=bad.run(None,{'image':x})[0]
    expected=np.fromfile(a.probe/'logits-0.bin',dtype='<f4').reshape(1,80,307)
    weight_error=float(np.max(np.abs(altered-expected)));assert weight_error>100
    gain_only=sessions['reader'].run(None,{'image':x*.5})[0];gain_only_error=float(np.max(np.abs(gain_only-expected)))
    scaled=sessions['reader'].run(None,{'image':(x+1)*.5})[0];scaling_error=float(np.max(np.abs(scaled-expected)));assert scaling_error>1e-2
    b=reference[0]['box'];wrong,_=infer_ocr.read_region(image,[b[0]+20,b[1],b[2]+20,b[3]],sessions['reader'],charset);assert wrong!=reference[0]['text']
    path=a.package/'charset.txt';original=path.read_bytes()
    try:
        text=original.decode();path.write_text(text[1:]+text[0])
        try:infer_ocr.open_ocr(a.package)
        except ValueError as e:vocabulary_error=str(e)
        else:raise AssertionError('wrong vocabulary accepted')
    finally:path.write_bytes(original)
    a.output.write_text(json.dumps(dict(passed=True,reader=rows,full_image=dict(regions=len(left),all_transcriptions_equal=True,minimum_box_iou=min(overlaps)),controls=dict(reader_weight_error=weight_error,gain_only_error=gain_only_error,wrong_normalization_error=scaling_error,wrong_crop_text=wrong,vocabulary_error=vocabulary_error),model_sha256=json.loads((a.package/'reader-manifest.json').read_text())['model_sha256']),indent=2)+'\n')


if __name__=='__main__':main()
