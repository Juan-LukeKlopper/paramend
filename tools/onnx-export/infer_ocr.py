#!/usr/bin/env python3
"""Complete independent image-to-text OCR with ONNX Runtime and Pillow.

No Rust library, training engine, dataset or source checkpoint is used at runtime.
Text decoding reuses the existing independently implemented detector decoder.
"""
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort
import verify
import infer


def open_ocr(package, threads=4, flush_reader_subnormals=False):
    if not 1 <= threads <= 64: raise ValueError("threads must be 1..64")
    sessions,_,_=infer.open_runtime(package, threads)
    metadata=json.loads((package/'reader-manifest.json').read_text())
    if json.loads((package/'manifest.json').read_text())['checkpoint']['sha256']!=metadata['model_sha256']:raise ValueError('reader and encoder checkpoint composition mismatch')
    if hashlib.sha256((package/'reader.onnx').read_bytes()).hexdigest()!=metadata['reader_onnx_sha256']:
        raise ValueError('reader graph identity mismatch')
    charset=(package/'charset.txt').read_text()
    if hashlib.sha256(charset.encode()).hexdigest()!='e7d27e53d2e1abdbca7b2f24b8078c90bf0d99e372f6c541af4b218774feba5e':
        raise ValueError('reader vocabulary mismatch')
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    reader_source=str(package/'reader.onnx')
    if flush_reader_subnormals:
        import onnx
        from onnx import numpy_helper
        model=onnx.load(reader_source)
        changed=0
        for init in model.graph.initializer:
            if not init.name.startswith('reader/'):continue
            values=numpy_helper.to_array(init)
            if values.dtype!=np.float32:raise ValueError('reader weights must be FP32')
            mask=(np.abs(values)>0)&(np.abs(values)<np.finfo(np.float32).tiny)
            changed+=int(mask.sum())
            if mask.any():init.CopyFrom(numpy_helper.from_array(np.where(mask,np.float32(0),values),init.name))
        for key,value in [('reader_weight_transform','subnormals-zero-fp32-v1'),('reader_weights_changed',str(changed))]:
            item=model.metadata_props.add();item.key=key;item.value=value
        reader_source=model.SerializeToString()
    sessions['reader']=ort.InferenceSession(reader_source,options,providers=['CPUExecutionProvider'])
    return sessions,charset


def read_region(image,box,session,charset,profile=None):
    profile = {} if profile is None else profile
    started=time.perf_counter()
    rect=(math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3]))
    crop=image.crop(rect)
    profile["crop_extraction"]=profile.get("crop_extraction",0)+time.perf_counter()-started
    started=time.perf_counter()
    width=max(1,round(48*crop.width/crop.height))
    strip=np.asarray(crop.resize((width,48),Image.Resampling.BILINEAR))
    profile["crop_resize"]=profile.get("crop_resize",0)+time.perf_counter()-started
    profile.setdefault("strip_widths",[]).append(width)
    starts=[0] if width<=320 else list(range(0,width-320+224,224))
    kept=[]
    for start in starts:
        started=time.perf_counter()
        window=np.full((48,320,3),127,dtype=np.uint8);take=min(320,width-start);window[:,:take]=strip[:,start:start+take]
        input=(window.astype(np.float32)/np.float32(127.5)-np.float32(1)).transpose(2,0,1)[None]
        profile['reader_window_preparation']=profile.get('reader_window_preparation',0)+time.perf_counter()-started
        started=time.perf_counter()
        logits=session.run(None,{'image':input})[0][0]
        profile['reader_execution']=profile.get('reader_execution',0)+time.perf_counter()-started
        profile['reader_windows']=profile.get('reader_windows',0)+1
        started=time.perf_counter()
        low=0 if start==0 else 12
        high=min(80,math.ceil((width-start)/4)) if start+320>=width else 68
        kept.extend(logits[low:high])
        profile["ctc_stitch_decode"]=profile.get("ctc_stitch_decode",0)+time.perf_counter()-started
    started=time.perf_counter()
    previous=0;text=[];conf=[]
    for row in kept:
        label=int(row.argmax())
        if label and label!=previous:
            text.append(charset[label-1]);p=np.exp(row-row.max());conf.append(float(p[label]/p.sum()))
        previous=label
    profile['ctc_stitch_decode']=profile.get('ctc_stitch_decode',0)+time.perf_counter()-started
    return ''.join(text),float(np.mean(conf)) if conf else 0


def predict(package,image,sessions,charset,confidence=.3,max_regions=128,profile=None,crop_padding=0.):
    profile = {} if profile is None else profile
    started=time.perf_counter()
    if not 0<=confidence<=1 or not 1<=max_regions<=4096:raise ValueError('invalid operating point')
    if not 0<=crop_padding<=.25:raise ValueError("crop padding must be finite and 0..0.25")
    image=image.convert('RGB');w,h=image.size
    canvas=json.loads((package/'preprocessing.json').read_text())['canvas']
    data,rw,rh,_=verify.letterbox(np.asarray(image),w,h,canvas);masks=verify.scale_masks(canvas,rh,rw)
    profile['pixel_preprocessing']=time.perf_counter()-started
    enc=sessions['encoder'];neck=sessions['neck_head']
    started=time.perf_counter()
    encoded=dict(zip((o.name for o in enc.get_outputs()),enc.run(None,dict(image=data,**masks))))
    profile['shared_encoder']=time.perf_counter()-started
    started=time.perf_counter()
    outputs=neck.run(None,dict(e=encoded['E'],s16=encoded['S16'],s8=encoded['S8'],mask16=masks['mask_16'],mask8=masks['mask_8']))
    profile['detection_neck_head']=time.perf_counter()-started
    started=time.perf_counter()
    raw=next(v for v in outputs if v.shape==(1,canvas//8,canvas//8,10))
    labels=json.loads((package/'labels.json').read_text())['classes']
    # Existing decoder accepts a channel specification; select only its text channels.
    contract=dict(grid_extent=canvas//8,confidence=confidence,nms_iou=.5,valid_extent=[math.ceil(rh/8),math.ceil(rw/8)],objects_only=True,kinds={'object':labels[1]})
    detections=verify.decode(raw,contract)
    profile["proposal_filter_nms"]=time.perf_counter()-started
    regions=[]
    for d in detections:
        started=time.perf_counter()
        row,column=d['cell'];v=raw[0,row,column];spec=labels[1]
        # The native decoder forms fractions in f32, then Frame restores via f64
        # independently rounded scale and casts back to f32 before crop rounding.
        width=np.abs(v[spec['width_channel']]);height=np.abs(v[spec['height_channel']])
        cx=np.float32(column)+v[spec['offset_x_channel']];cy=np.float32(row)+v[spec['offset_y_channel']]
        b=[np.float32((cx-width/np.float32(2))/np.float32(canvas//8)),np.float32((cy-height/np.float32(2))/np.float32(canvas//8)),np.float32((cx+width/np.float32(2))/np.float32(canvas//8)),np.float32((cy+height/np.float32(2))/np.float32(canvas//8))]
        box=[float(np.clip(np.float32(float(b[0])*canvas/(rw/w)),0,w)),float(np.clip(np.float32(float(b[1])*canvas/(rh/h)),0,h)),float(np.clip(np.float32(float(b[2])*canvas/(rw/w)),0,w)),float(np.clip(np.float32(float(b[3])*canvas/(rh/h)),0,h))]
        if box[2]<=box[0] or box[3]<=box[1]:continue
        profile['coordinate_restoration']=profile.get('coordinate_restoration',0)+time.perf_counter()-started
        crop_box=box
        if crop_padding:
            b=np.asarray(box,dtype=np.float32);pad=np.float32(crop_padding)
            dx=(b[2]-b[0])*pad;dy=(b[3]-b[1])*pad
            crop_box=[max(0,float(b[0]-dx)),max(0,float(b[1]-dy)),min(w,float(b[2]+dx)),min(h,float(b[3]+dy))]
        text,score=read_region(image,crop_box,sessions['reader'],charset,profile)
        regions.append(dict(box_px=box,text=text,detection_confidence=d['score'],recognition_confidence=score))
        if len(regions)==max_regions:break
    regions.sort(key=lambda r:(r['box_px'][1],r['box_px'][0]))
    result=dict(image_width=w,image_height=h,regions=regions,runtime='ONNX Runtime CPU; no Rust runtime',model_sha256=json.loads((package/'reader-manifest.json').read_text())['model_sha256'])
    metadata=sessions['reader'].get_modelmeta().custom_metadata_map
    if 'reader_weight_transform' in metadata:result['reader_numeric_contract']=metadata
    if crop_padding:result["crop_padding_fraction"]=crop_padding
    return result


def load_rgb(path, raw_size=None):
    """Load stored-raster RGB. Optional raw input is packed RGB8, row-major, no EXIF.

    Raw dimensions and exact byte count are checked. This is the cross-runtime
    pixel contract; ordinary JPEG files remain accepted with decoder-specific pixels.
    """
    if raw_size is None:
        return Image.open(path).convert('RGB')
    width,height=raw_size
    if not 1<=width<=16384 or not 1<=height<=16384 or width*height>64*1024*1024:
        raise ValueError('raw RGB dimensions exceed supported bounds')
    data=Path(path).read_bytes()
    if len(data)!=width*height*3:raise ValueError('raw RGB byte count mismatch')
    return Image.frombytes('RGB',(width,height),data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('package',type=Path);p.add_argument('image',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--confidence',type=float,default=.3)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--flush-reader-subnormals',action='store_true',help='opt into zeroing only subnormal FP32 reader weights; no global floating-point changes')
    p.add_argument('--crop-padding',type=float,default=0.)
    p.add_argument('--raw-rgb',type=int,nargs=2,metavar=('WIDTH','HEIGHT'))
    a=p.parse_args();sessions,charset=open_ocr(a.package,a.threads,a.flush_reader_subnormals)
    a.output.write_text(json.dumps(predict(a.package,load_rgb(a.image,a.raw_rgb),sessions,charset,a.confidence,crop_padding=a.crop_padding),indent=2)+'\n')
