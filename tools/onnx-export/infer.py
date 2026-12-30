#!/usr/bin/env python3
"""Independent ONNX image inference. No Rust runtime or source checkout needed."""
import argparse,json,pathlib,sys
sys.dont_write_bytecode=True
import verify

def pool(features,side,bbox,valid):
    import numpy as np
    f=np.asarray(features,dtype=np.float32).reshape(side*side,512)
    b=np.array([max(0,bbox[0]),max(0,bbox[1]),min(valid[0],bbox[2]),min(valid[1],bbox[3])],dtype=np.float32)
    out=np.zeros(512,dtype=np.float32);total=np.float32(0)
    for y in range(side):
        for x in range(side):
            overlap=np.float32(max(np.float32(0),min(b[2],np.float32(x+1)/side)-max(b[0],np.float32(x)/side))*max(np.float32(0),min(b[3],np.float32(y+1)/side)-max(b[1],np.float32(y)/side)))
            if overlap>0:out+=f[y*side+x]*overlap;total=np.float32(total+overlap)
    if total<=0:raise ValueError('region has no valid image area')
    out/=total
    # Rust's reference uses a sequential f32 sum. Preserve that numerical contract here.
    square=np.float32(0)
    for v in out:square=np.float32(square+np.float32(v*v))
    rms=np.sqrt(np.float32(square/512+np.float32(1e-12)))
    return (out/rms).reshape(1,512)

def open_runtime(package,threads=4):
    import onnx,onnxruntime as ort
    package=pathlib.Path(package)
    errors,_=verify.check_hashes(str(package),verify.Recorder(quiet=True))
    if errors:raise ValueError('package hashes failed: '+str(errors))
    sessions,tooling=verify.open_sessions(str(package),True,threads)
    spec=verify.load_json(str(package/'specialization.json')) if (package/'specialization.json').exists() else None
    if spec:
        classes=verify.load_json(str(package/'classes.json'))['classes']
        if classes != [dict(id=i,name=n) for i,n in enumerate(spec['classes'])]:raise ValueError('class mapping differs from specialization')
        if spec['confidence'] != spec['operating_point']['confidence'] or spec['nms_iou'] != spec['operating_point']['nms_iou']:raise ValueError('operating point differs from specialization')
        declared=json.loads(spec['training_state_model']['architecture'].split('classes=',1)[1])
        if declared != spec['classes']:raise ValueError('class mapping differs from trained model')
        onnx.checker.check_model(str(package/'classifier.onnx'))
        options=ort.SessionOptions();options.intra_op_num_threads=threads;options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sessions['classifier']=ort.InferenceSession(str(package/'classifier.onnx'),options,providers=['CPUExecutionProvider'])
    return sessions,tooling,spec

def predict(package,image_path,sessions,tooling,spec,confidence=None):
    import numpy as np
    package=pathlib.Path(package);image_path=pathlib.Path(image_path)
    canvas=verify.load_json(str(package/'preprocessing.json'))['canvas']
    w,h,data,mode=verify.decode_png(image_path.read_bytes());rgb=verify.to_rgb(mode,data,w,h)
    image,rw,rh,_=verify.letterbox(rgb,w,h,canvas);masks=verify.scale_masks(canvas,rh,rw)
    enc=sessions['encoder'];neck=sessions['neck_head']
    outputs=dict(zip((o.name for o in enc.get_outputs()),enc.run(None,dict(image=image,**masks))))
    named=dict(zip((o.name for o in neck.get_outputs()),neck.run(None,dict(e=outputs['E'],s16=outputs['S16'],s8=outputs['S8'],mask16=masks['mask_16'],mask8=masks['mask_8']))))
    head=next(v for v in named.values() if v.shape==(1,canvas//8,canvas//8,10))
    post=verify.load_json(str(package/'postprocessing.json'));labels=verify.load_json(str(package/'labels.json'))
    contract=dict(grid_extent=post['input']['grid'],confidence=post['steps'][2]['confidence'],nms_iou=post['steps'][5]['nms_iou'],kinds=dict(zip(['object','text'],labels['classes'])))
    if spec:contract.update(confidence=0.0,nms_iou=spec['nms_iou'],valid_extent=[(rh+7)//8,(rw+7)//8],objects_only=True)
    detections=verify.decode(head,contract);result=[]
    threshold=spec['confidence'] if spec and confidence is None else confidence
    for d in detections:
        b=d['canvas_box']
        # Half-open clipping and per-axis independently rounded scale, as in native Frame.
        bbox=[max(0,min(w,b[0]*canvas*w/rw)),max(0,min(h,b[1]*canvas*h/rh)),max(0,min(w,b[2]*canvas*w/rw)),max(0,min(h,b[3]*canvas*h/rh))]
        if spec:
            if bbox[2]<=bbox[0] or bbox[3]<=bbox[1]:continue
            clipped=[bbox[0]/w*rw/canvas,bbox[1]/h*rh/canvas,bbox[2]/w*rw/canvas,bbox[3]/h*rh/canvas]
            region=pool(outputs['E'],canvas//32,clipped,[rw/canvas,rh/canvas])
            probabilities=sessions['classifier'].run(None,{'region':region})[0][0]
            cls=int(np.argmax(probabilities));prob=float(probabilities[cls]);score=float(np.float32(np.float32(d['score'])*np.float32(prob)))
            if score<threshold:continue
            result.append(dict(bbox=bbox,class_id=cls,class_name=spec['classes'][cls],confidence=score,class_probability=prob,objectness=d['score'],cell=d['cell']))
        else:d['bbox_original_px']=bbox;result.append(d)
    if spec:result.sort(key=lambda d:(-d['confidence'],d['cell']))
    return dict(image=str(image_path),image_sha256=verify.sha256_file(str(image_path)),width=w,height=h,canvas=canvas,detections=result,runtime=tooling)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=pathlib.Path);p.add_argument('image',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--confidence',type=float,help='Override deployment confidence for explicit evaluation')
    a=p.parse_args();sessions,tooling,spec=open_runtime(a.package)
    result=predict(a.package,a.image,sessions,tooling,spec,a.confidence)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(f"{len(result['detections'])} detections -> {a.output}")
if __name__=='__main__':main()
