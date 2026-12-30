# Paramend Python binding notices

The original binding and example code uses the [MIT licence](LICENSE).
The package also includes operations adapted from the
[Oasis reference implementation](https://huggingface.co/phanerozoic/oasis/tree/3d7967510c10fcdbca48a6ab325287ce3307d9fb)
under [Apache-2.0](LICENSES/Apache-2.0.txt).

[neck_model.py](examples/external_training/neck_model.py) translates the
Oasis neck and head operations and the target, mask and letterbox geometry
from the Paramend Rust implementation into PyTorch. Its opening notice
identifies the upstream revision, source hashes and changes. The supervised
loss is original Paramend work.

Oasis credits Cactus Compute for the Mirage equations and the Needle 3
reference for the decoder. These credits do not imply endorsement.
