#!/usr/bin/env python3
"""Independent dense dequantization and SentencePiece tokenizer controls.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit verified inputs and
exclusive output; upstream arithmetic follows the pinned reference. SentencePiece is an external
prerequisite (recorded in the output); no network access is performed.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    load_verified_reference,
    require_absent,
    sha256_file,
    verify_archive,
    write_exclusive_text,
)


def semantic_tokenizer(vocab):
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb
    model=pb.ModelProto()
    model.trainer_spec.model_type=pb.TrainerSpec.BPE
    model.trainer_spec.byte_fallback=True
    model.trainer_spec.pad_id=vocab.pad;model.trainer_spec.eos_id=vocab.eos
    model.trainer_spec.bos_id=vocab.bos;model.trainer_spec.unk_id=vocab.unk
    model.normalizer_spec.name='identity'
    model.normalizer_spec.add_dummy_prefix=vocab.add_dummy_prefix
    model.normalizer_spec.remove_extra_whitespaces=False
    model.normalizer_spec.escape_whitespaces=True
    for text,score,typ in zip(vocab.pieces,vocab.scores,vocab.types):
        piece=model.pieces.add();piece.piece=text;piece.score=score
        piece.type=[1,2,3,4,6][typ]
    return spm.SentencePieceProcessor(model_proto=model.SerializeToString())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True)
    p.add_argument('--archive',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--records',type=int,nargs='+',default=[0,2,239])
    a=p.parse_args()
    out=require_absent(a.output,'--output')
    if not out.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out.parent}")
    verify_archive(a.archive)
    r=load_verified_reference(a.reference,'mirage_reference')
    import numpy as np
    import sentencepiece as spm
    arc=r.Archive(a.archive);vocab=r.vocab_of(arc)
    cases=[]
    for index in a.records:
        e=arc.entries[index]
        assert e.dtype=='cq'
        x=np.sin(np.arange(e.shape[-1],dtype=np.float64)*.17)
        w=arc.array(index).reshape(-1,e.shape[-1])
        cases.append(dict(index=index,input=x.astype(np.float32).tolist(),output=(w@x.astype(np.float32).astype(np.float64)).tolist()))
    processor=semantic_tokenizer(vocab)
    strings=['? animal=cat|dog; n#0..3; note$12; where@animal\n','cat','-','\n','<think>red cup</think>','café Łódź 日本語','two  spaces']
    out_payload=dict(cases=cases,token_strings=strings,token_ids=[processor.encode(s) for s in strings],
             sentencepiece_version=spm.__version__,tokenizer_sha256=r.sha256(a.archive),
             producer='scripts/reference_compact_probe.py',producer_sha256=sha256_file(pathlib.Path(__file__)),
             numpy_version=np.__version__)
    write_exclusive_text(out, json.dumps(out_payload,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':main()
