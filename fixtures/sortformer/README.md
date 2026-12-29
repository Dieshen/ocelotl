# Sortformer fixtures

`speaker_cache.json` holds the frames NVIDIA's own code keeps in the speaker cache, for
14 synthetic recordings. `crates/models/tests/sortformer_speaker_cache.rs` reads it.
It contains no model weights and no audio.

## Where it comes from

`generate_speaker_cache.py` runs NeMo's `SortformerModules.streaming_update`, unmodified.
Hugging Face Transformers has a separate version of the cache; it runs on the same input,
and the script stops if the two ever keep different frames.

| | Pinned at | Licence |
|---|---|---|
| NVIDIA-NeMo/NeMo, `nemo/collections/asr/modules/sortformer_modules.py` | `3d4a2ceb8bd8adf81e7ab6ba615f28d188636c73` | Apache-2.0 |
| huggingface/transformers, `src/transformers/models/nemotron3_diarization/modular_nemotron3_diarization.py` | `6081979a714407df8e8541fd6e4926b380271f94` | Apache-2.0 |
| PyTorch | 2.16.0, CPU | BSD-3-Clause and others |

Neither file is copied here. NeMo is not installed either: its one file runs on stand-ins
for what it imports, which are two base classes, a logger, and helpers this path does not
call. The script checks both files' SHA-256 first, and stops on any network or process use.

To run it again, put the two files in one folder, then:

```sh
pip install torch==2.16.0
python -I fixtures/sortformer/generate_speaker_cache.py FOLDER
```

It must give the same file, byte for byte. Tests and CI only read the result.

## What is in it

Each case has the sizes, a recipe for the probabilities, and the cache after every step
that changed it. Frames are numbered from the start of the recording; `-1` is a slot that
holds the learned silence embedding. Probabilities are whole numbers of 1/65,536 worked
out from the recipe, so the test computes the same `f32` and nothing large is stored.

**Ties.** A frame kept for two speakers is in the cache twice with the same score, so
overlapped speech makes exact ties. NeMo leaves their order to `torch.topk`, which
promises none. The fixture has the lower index win, as NVIDIA's NeMo-Speech.cpp does. In
these recordings only copies of a frame tie, so the rule changes the order of the kept
frames and never which are kept. The script checks that, and
`steps_reordered_by_the_tie_rule` counts the steps it changed. Two different frames with
exactly equal scores would be another matter, and are not in the fixture.

## What it does not cover

- Averaging the network's 10 ms outputs to the cache's 80 ms frames: these are already
  averages.
- Probabilities from the real network, or how much the order of the kept frames matters
  to it.
