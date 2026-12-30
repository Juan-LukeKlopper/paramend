# Paramend roadmap

Paramend helps developers adapt compact models and check what survives training,
compression and deployment. The first supported architecture is Mirage.

**Start here.** [Build from source](docs/guides/QUICKSTART.md), check the
[tested configurations](docs/release/TESTED_ON.md) and pick an
[open issue](https://github.com/Juan-LukeKlopper/paramend/issues).
For the next developer release, start with experiment identity. A replay
needs reliable input hashes before two runs can be compared.

## How to read the targets

The version numbers give the proposed order. They carry no fixed dates.
[GitHub milestones](https://github.com/Juan-LukeKlopper/paramend/milestones)
track current progress. Each issue lists its completion checks. The optional
queue can proceed independently when the right inputs and hardware are available.

A research issue can close with a negative result. Record the baseline, held-out
data, controls, uncertainty and regressions. Require separate evidence before
claiming support. Keep the CPU reference, original Mirage identities and
numerical tolerances intact. Review changes to public formats separately.

## [v0.1.0](https://github.com/Juan-LukeKlopper/paramend/milestone/1) — Source alpha

Verify the native CPU workflows, automated checks and source archive. Distribute source only.

- [#1 Verify the source-only v0.1.0 alpha release](https://github.com/Juan-LukeKlopper/paramend/issues/1)

## [v0.2.0](https://github.com/Juan-LukeKlopper/paramend/milestone/2) — Reproducible experiments

Make it possible to explain, repeat and compare adaptations from their recorded inputs.

- [#2 Reject ambiguous experiment comparisons](https://github.com/Juan-LukeKlopper/paramend/issues/2)
- [#3 Replay an adaptation from a clean directory](https://github.com/Juan-LukeKlopper/paramend/issues/3)
- [#4 Report which training examples a run used](https://github.com/Juan-LukeKlopper/paramend/issues/4)

## [v0.3.0](https://github.com/Juan-LukeKlopper/paramend/milestone/3) — Training performance

Measure end-to-end cost and establish where alternative backends agree with the CPU reference.

- [#5 Measure and reduce repeated encoder work](https://github.com/Juan-LukeKlopper/paramend/issues/5)
- [#6 Diagnose the B580 full-encoder gradient discrepancy](https://github.com/Juan-LukeKlopper/paramend/issues/6)
- [#7 Compare training backends on identical inputs](https://github.com/Juan-LukeKlopper/paramend/issues/7)

## [v0.4.0](https://github.com/Juan-LukeKlopper/paramend/milestone/4) — Compact deployment

Measure what changes when the same model runs in a browser or a compact representation.

- [#8 Compare browser and native compact inference](https://github.com/Juan-LukeKlopper/paramend/issues/8)
- [#9 Measure the accuracy cost of compact storage](https://github.com/Juan-LukeKlopper/paramend/issues/9)
- [#10 Evaluate learning from compact weights](https://github.com/Juan-LukeKlopper/paramend/issues/10)

## [v0.5.0](https://github.com/Juan-LukeKlopper/paramend/milestone/5) — Learning and retention

Measure gains and regressions on independent evaluation sets before extending the trainer.

- [#11 Measure retention when combining specialists](https://github.com/Juan-LukeKlopper/paramend/issues/11)
- [#12 Separate data coverage from repeated sampling](https://github.com/Juan-LukeKlopper/paramend/issues/12)
- [#13 Test improvements to an existing Mirage capability](https://github.com/Juan-LukeKlopper/paramend/issues/13)
- [#14 Measure forgetting and transfer across tasks](https://github.com/Juan-LukeKlopper/paramend/issues/14)

## [v0.6.0](https://github.com/Juan-LukeKlopper/paramend/milestone/6) — Grounded semantic responses

Determine when image evidence changes a deployed answer and when abstention is appropriate.

- [#15 Explain abstention in the deployed decoder](https://github.com/Juan-LukeKlopper/paramend/issues/15)

## [v0.7.0](https://github.com/Juan-LukeKlopper/paramend/milestone/7) — Selective capacity

Determine whether a small expansion helps enough to justify a distinct model variant.

- [#16 Evaluate selective expansion against a matched baseline](https://github.com/Juan-LukeKlopper/paramend/issues/16)

## [v1.0.0](https://github.com/Juan-LukeKlopper/paramend/milestone/8) — Stable interfaces

Document supported contracts, compatibility and reproducibility using evidence from tagged builds.

- [#17 Define compatibility and migration guarantees](https://github.com/Juan-LukeKlopper/paramend/issues/17)
- [#18 Verify installation and recovery on supported hosts](https://github.com/Juan-LukeKlopper/paramend/issues/18)

## [Optional](https://github.com/Juan-LukeKlopper/paramend/milestone/9) — Independent investigations

Pick these up separately when suitable hardware, data rights and maintainers are available. No release depends on the whole list.

- [#19 Write a reproducible technical note on a corrected experiment](https://github.com/Juan-LukeKlopper/paramend/issues/19)
- [#20 Demonstrate screenshot and form understanding end to end](https://github.com/Juan-LukeKlopper/paramend/issues/20)
- [#21 Evaluate native Windows support](https://github.com/Juan-LukeKlopper/paramend/issues/21)
- [#22 Test browser inference on mobile and WebGPU](https://github.com/Juan-LukeKlopper/paramend/issues/22)
- [#23 Assess portable prebuilt binaries](https://github.com/Juan-LukeKlopper/paramend/issues/23)
- [#24 Prepare a registry packaging review](https://github.com/Juan-LukeKlopper/paramend/issues/24)
- [#25 Design a Python training and data interface](https://github.com/Juan-LukeKlopper/paramend/issues/25)
- [#26 Evaluate Python tensor exchange and PyTorch conversion](https://github.com/Juan-LukeKlopper/paramend/issues/26)
- [#27 Investigate broader ONNX export coverage](https://github.com/Juan-LukeKlopper/paramend/issues/27)
- [#28 Measure half-precision computation](https://github.com/Juan-LukeKlopper/paramend/issues/28)
- [#29 Compare against the official Cactus runtime](https://github.com/Juan-LukeKlopper/paramend/issues/29)
- [#30 Review unmaintained transitive dependencies](https://github.com/Juan-LukeKlopper/paramend/issues/30)
- [#31 Check documentation accessibility manually](https://github.com/Juan-LukeKlopper/paramend/issues/31)

## Contributing evidence

Follow [CONTRIBUTING.md](CONTRIBUTING.md). Link the exact revision and report
the commands, tool versions, asset hashes and observed results. Keep model
weights, datasets, personal information and private logs out of public issues.
See the [known limits](docs/reference/LIMITATIONS.md) before extending a claim.
