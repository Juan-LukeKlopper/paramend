#!/usr/bin/env python3
"""Prepare a fixed Oxford-IIIT Pet subset. Downloads only with --download.
Use current Python 3.11+ and Pillow 12.3.0. Place zlib-ng-2.3.3.tar.gz
in the archives directory to build the pinned PNG filter with cc and make.
Without it the local encoder must reproduce the same exact manifest.

Selection rule: sort the official trainval sample IDs by
SHA-256(UTF-8("paramend-pets-selection-v2:" + sample_id)) ascending and take the
first 160 eligible head-annotated files. The first 96 become train, the next 32
validation and the last 32 the sealed test split. Official test data is never
used. The ordering input bytes are explicit so the cohort identity is
reproducible.
"""
import argparse, hashlib, io, json, pathlib, tarfile, urllib.request, xml.etree.ElementTree as ET
import struct, subprocess, tempfile, zlib
from PIL import Image

SOURCE = 'https://www.robots.ox.ac.uk/~vgg/data/pets/'
URL = 'https://thor.robots.ox.ac.uk/~vgg/data/pets/'
SELECTION_PREFIX = 'paramend-pets-selection-v2:'
DATASET_ID = 'oxford-iiit-pet-heads-subset-v2'
TRAIN_COUNT = 96
VALIDATION_COUNT = 32
TEST_COUNT = 32
SUBSET_COUNT = TRAIN_COUNT + VALIDATION_COUNT + TEST_COUNT


def sha(b):
    return hashlib.sha256(b).hexdigest()


def selection_key(sample_id):
    return sha((SELECTION_PREFIX + sample_id).encode('utf-8'))


def ordered_names(trainval_text):
    return sorted(
        (line.split()[0] for line in trainval_text.splitlines() if line.strip()),
        key=selection_key,
    )


def split_for_index(index):
    if not 0 <= index < SUBSET_COUNT:
        raise ValueError(f'subset index {index} is outside 0..{SUBSET_COUNT - 1}')
    if index < TRAIN_COUNT:
        return 'train'
    if index < TRAIN_COUNT + VALIDATION_COUNT:
        return 'validation'
    return 'test'


def selection_description():
    return ('SHA-256 of UTF-8 bytes (prefix "paramend-pets-selection-v2:" + trainval sample_id); '
            'ascending digest order; first 160 eligible head-annotated files')


def dhash(im):
    im = im.convert('L').resize((9, 8))
    v = list(im.tobytes())
    return sum((v[y * 9 + x] > v[y * 9 + x + 1]) << (y * 8 + x) for y in range(8) for x in range(8))


# The canonical manifest binds encoded bytes, including ICC profiles. Some
# Python distributions link Pillow and Python to different deflate engines.
ENCODER = 'zlib-ng-2.3.3.tar.gz'
ENCODER_SHA = 'f9c65aa9c852eb8255b636fd9f07ce1c406f061ec19a2e7d508b318ca0c907d1'
MANIFEST_SHA = '412e884e9599a31649f3073f84b0fdb689e48118415ae500fb81c640c3360fca'

# One process per stream. Only the uncompressed, locally produced PNG scanlines
# or ICC profile reach this filter. Use the same deflate parameters as Pillow.
_FILTER = r"""
#include <stdio.h>
#include <zlib.h>

int main(int argc, char **argv) {
    unsigned char input[65536], output[65536];
    z_stream s = {0};
    if (argc != 2) return 1;
    int pixels = argv[1][0] == 'p';
    if (deflateInit2(&s, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 15,
                     pixels ? 9 : 8, pixels ? Z_FILTERED : Z_DEFAULT_STRATEGY) != Z_OK)
        return 2;
    for (;;) {
        if (!s.avail_in && !feof(stdin)) {
            s.next_in = input;
            s.avail_in = (uInt)fread(input, 1, sizeof input, stdin);
            if (ferror(stdin)) return 3;
        }
        s.next_out = output;
        s.avail_out = sizeof output;
        int rc = deflate(&s, feof(stdin) ? Z_FINISH : Z_NO_FLUSH);
        size_t n = sizeof output - s.avail_out;
        if (fwrite(output, 1, n, stdout) != n) return 4;
        if (rc == Z_STREAM_END) break;
        if (rc != Z_OK) return 5;
    }
    return deflateEnd(&s) != Z_OK || fflush(stdout) != 0;
}
"""


def build_encoder(archive, scratch):
    """Compile the verified external source privately. Never install globally."""
    if archive.stat().st_size > 8 * 1024 * 1024:
        raise ValueError(f'{ENCODER}: oversized source archive')
    data = archive.read_bytes()
    if sha(data) != ENCODER_SHA:
        raise ValueError(f'{ENCODER}: archive SHA-256 mismatch')
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as source:
        if not hasattr(tarfile, 'data_filter'):
            raise RuntimeError('Use Python 3.11.4 or later for safe source extraction')
        source.extractall(scratch, filter='data')
    root = scratch / 'zlib-ng-2.3.3'
    binary = scratch / 'compress'
    (scratch / 'compress.c').write_text(_FILTER)
    for cmd in (['./configure', '--zlib-compat', '--without-new-strategies', '--static'],
                ['make', '-j2', 'libz.a'],
                ['cc', '-I.', str(scratch / 'compress.c'), 'libz.a', '-o', str(binary)]):
        subprocess.run(cmd, cwd=root, check=True, stdout=subprocess.DEVNULL)
    return binary


def png_chunk(tag, payload):
    return (struct.pack('>I', len(payload)) + tag + payload
            + struct.pack('>I', zlib.crc32(tag + payload)))


def canonical_png(image, encoder):
    """Preserve Pillow's filters and metadata. Normalize only compression."""
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    data = stream.getvalue()
    if encoder is None:
        return data

    def compress(kind, raw):
        result = subprocess.run([encoder, kind], input=raw, check=True, stdout=subprocess.PIPE)
        if zlib.decompress(result.stdout) != raw:
            raise ValueError('PNG compression round-trip failed')
        return result.stdout

    output = bytearray(data[:8])
    pixels = bytearray()
    offset = 8
    while offset < len(data):
        size, tag = struct.unpack_from('>I4s', data, offset)
        body = data[offset + 8:offset + 8 + size]
        offset += 12 + size
        if tag == b'IDAT':
            pixels.extend(body)
            continue
        if tag == b'iCCP':
            name, compressed = body.split(b'\0\0', 1)
            body = name + b'\0\0' + compress('icc', zlib.decompress(compressed))
        if tag == b'IEND':
            packed = compress('pixels', zlib.decompress(pixels))
            for start in range(0, len(packed), 65536):
                output.extend(png_chunk(b'IDAT', packed[start:start + 65536]))
        output.extend(png_chunk(tag, body))
    return bytes(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives', type=pathlib.Path, required=True)
    p.add_argument('--output', type=pathlib.Path, required=True)
    p.add_argument('--download', action='store_true')
    p.add_argument('--encoder-source', type=pathlib.Path,
                   help='verified zlib-ng 2.3.3 archive for reproducible PNG compression')
    a = p.parse_args()
    a.archives.mkdir(parents=True, exist_ok=True)
    for name in ['images.tar.gz', 'annotations.tar.gz']:
        path = a.archives / name
        if not path.exists():
            if not a.download:
                p.error(f'{path} missing; supply archives or use --download')
            urllib.request.urlretrieve(URL + name, path)
    expected = {
        'images.tar.gz': '67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d',
        'annotations.tar.gz': '52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91',
    }
    for name, digest in expected.items():
        if sha((a.archives / name).read_bytes()) != digest:
            p.error(f'{name}: archive SHA-256 mismatch')
    if a.output.exists():
        p.error('output already exists; choose an empty destination')
    with tempfile.TemporaryDirectory() as tmp:
        source = a.encoder_source or a.archives / ENCODER
        encoder = None
        if a.encoder_source or source.exists():
            encoder = build_encoder(source, pathlib.Path(tmp).resolve())
        prepare(a, encoder)


def prepare(a, encoder):
    with tarfile.open(a.archives / 'annotations.tar.gz') as annotations, tarfile.open(a.archives / 'images.tar.gz') as images:
        available = {m.name: m for m in images.getmembers() if m.isfile()}
        trainval = annotations.extractfile('annotations/trainval.txt').read().decode()
        # Fixed subset and order, independent of filesystem or Python hash randomization.
        names = ordered_names(trainval)
        records = []
        seen = []
        skipped = []
        a.output.mkdir(parents=True)
        (a.output / 'images').mkdir()
        for name in names:
            xmlname = f'annotations/xmls/{name}.xml'
            try:
                xml = ET.fromstring(annotations.extractfile(xmlname).read())
            except KeyError:
                continue
            im = Image.open(io.BytesIO(images.extractfile(available[f'images/{name}.jpg']).read())).convert('RGB')
            fingerprint = dhash(im)
            if any((fingerprint - v).bit_count() == 0 or (fingerprint ^ v).bit_count() <= 6 for v in seen):
                skipped.append(name)
                continue
            seen.append(fingerprint)
            boxes = []
            for obj in xml.findall('object'):
                b = obj.find('bndbox')
                boxes.append([int(b.findtext('xmin')) - 1, int(b.findtext('ymin')) - 1,
                              int(b.findtext('xmax')), int(b.findtext('ymax'))])
            if not boxes:
                continue
            idx = len(records)
            split = split_for_index(idx)
            path = a.output / 'images' / f'{name}.png'
            path.write_bytes(canonical_png(im, encoder))
            records.append(dict(id=name, image=f'images/{name}.png', sha256=sha(path.read_bytes()),
                                width=im.width, height=im.height, split=split, group=name, boxes=boxes))
            if len(records) == SUBSET_COUNT:
                break
        assert len(records) == SUBSET_COUNT
        manifest = dict(dataset_id=DATASET_ID, source=SOURCE,
                        license='CC-BY-SA-4.0; image copyright remains with original owners; Parkhi et al., Cats and Dogs, CVPR 2012',
                        records=records)
        encoded = (json.dumps(manifest, indent=2) + '\n').encode()
        if sha(encoded) != MANIFEST_SHA:
            raise ValueError(f'Noncanonical manifest {sha(encoded)}. Use Pillow 12.3.0 and '
                             f'{ENCODER} in --archives. Retry in a new output directory.')
        (a.output / 'manifest.json').write_bytes(encoded)
        provenance = dict(
            source=SOURCE,
            archives={n: sha((a.archives / n).read_bytes()) for n in ['images.tar.gz', 'annotations.tar.gz']},
            split='96 train / 32 validation / 32 sealed test, all drawn from official trainval; official test never used',
            selection=selection_description(),
            coordinates='VOC one-based inclusive -> zero-based half-open: xmin-1,ymin-1,xmax,ymax',
            near_duplicate_rule='greedy exclusion of 64-bit difference hashes within Hamming distance 6 across all retained records',
            near_duplicates_skipped=skipped,
            limitations='No animal identity metadata; perceptual hash is a heuristic, not proof of absence of shared animals. Sealed record metadata and hashes are validated, but test pixels never enter model evaluation or training.',
            attribution=manifest['license'],
        )
        (a.output / 'preparation.json').write_text(json.dumps(provenance, indent=2) + '\n')
        print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
