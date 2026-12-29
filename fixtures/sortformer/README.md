# Sortformer fixtures

Four sets, each with the script that made it: the [speaker cache](#speaker-cache), the
[front end](#front-end), the [encoder](#encoder) and the [head](#head). Tests and CI read the results and never
run the scripts. There are no weights of the released model here.

## Speaker cache

`speaker_cache.json` holds the frames NVIDIA's own code keeps in the speaker cache, for
14 synthetic recordings. `crates/models/tests/sortformer_speaker_cache.rs` reads it.
It contains no audio.

### Where it comes from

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

It must give the same file, byte for byte.

### What is in it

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

### What it does not cover

- Averaging the network's 10 ms outputs to the cache's 80 ms frames: these are already
  averages.
- Probabilities from the real network, or how much the order of the kept frames matters
  to it.

## Front end

`front_end.f32` holds the log-mel NVIDIA's own code gives for eight pieces of the
recordings in `fixtures/asr`, and `front_end.json` says which.
`crates/models/tests/sortformer_front_end.rs` reads them.

`generate_front_end.py` runs `FilterbankFeatures` from NeMo's
`nemo/collections/asr/parts/preprocessing/features.py`, unmodified, at the same commit,
licence and PyTorch version as above, on stand-ins for the imports it does not use here.
The settings are those of the released `model_config.yaml`. To run it again, put
`features.py` and the model file, as `model.gguf`, in one folder. The file's first 2 MiB
are enough.

```sh
python -I fixtures/sortformer/generate_front_end.py FOLDER
```

**The filterbank** is `preprocessor.fb` of `Nemotron-3-Diarization.q8_0.gguf` (Hugging Face
`nvidia/Nemotron-3-Diarization`, `52a432672732425e4c19765b9fec9b5810e6f4ba`), put in place
of the one NeMo would build. It is the Slaney table rounded to bfloat16. The table is not
stored here: the test builds it, and compares it with a fingerprint of the real one.

**The lengths** sit around what could go wrong: under one frame, one frame, under one
window, one sample either side of ten frames, a second of speech, and half a second at
-30 dBFS.

**Not covered:** audio that arrives in chunks, and whether the filterbank inside the
`.nemo` file is the same one.

## Encoder

A tiny encoder with random weights, and what NVIDIA's own code makes of it:
`encoder.i8` holds the weights, `encoder.f32` the input and every stage, and `encoder.json`
says how they are laid out and how far from them a right answer may be. The tests in
`crates/models/src/sortformer/encoder.rs` read them.

It is 32 wide with 2 heads and 2 blocks, and otherwise set up as the released model is. The
weights are whole numbers times a power of two, so Q8_0 holds them exactly. Its 53 frames
do not fill the last row of 8.

`generate_encoder.py` runs NeMo's `TransformerEncoder`, unmodified and in f32, at the same
commit, licence and PyTorch version as above, on stand-ins for the imports it does not use
here. To run it again, put these files of NeMo's in one folder: `transformer_encoder.py`,
`transformer_encoder_utils.py`, `multi_head_attention.py`, `subsampling.py` and
`features.py`. The script checks their SHA-256.

```sh
pip install torch==2.16.0 numpy
python -I fixtures/sortformer/generate_encoder.py FOLDER
```

Given the released model and a recording as well, it writes the same for the real encoder,
with its Q8_0 weights widened to f32. The opt-in test reads that folder:

```sh
python -I fixtures/sortformer/generate_encoder.py FOLDER MODEL.gguf OUT fixtures/asr/parity_jfk.wav
OCELOTL_SORTFORMER_GGUF=MODEL.gguf OCELOTL_SORTFORMER_ENCODER=OUT \
    cargo test --release -p ocelotl-models --lib sortformer_encoder -- --ignored --nocapture
```

**The limits** come from NeMo's values and the weights, not from ocelotl. Each stage is run
again in f64 with every operation disturbed by as much as f32 could round it. The furthest
a row moves in 16 runs, as a part of the row, times two, is the limit.

**In 8 bits.** On a CPU with VNNI ocelotl also rounds the inputs of Q8_0 layers to 8 bits. The
stages named `rounded_` are the f64 stages with that rounding, and have limits of their own,
for the furthest row and for the middle one. `rounded_block_` is a block on NeMo's input and
`rounded_chain_` the blocks in a row, the last norm at the end.

**Not covered:** positions that do not count from the first row given.

## Head

`head.i8`, `head.f32` and `head.json` are the same for what turns the encoder's rows into
speakers: a tiny one, 32 wide, then 8, for 3 speakers. The tests in
`crates/models/src/sortformer/head.rs` read them.

`generate_head.py` runs NeMo's `SortformerModules`, with the helpers of `generate_encoder.py`
next to it. It needs the same files and `sortformer_modules.py`.

```sh
python -I fixtures/sortformer/generate_head.py FOLDER
```

Given the released model and a recording, it also covers the whole network, from the joined
rows to the probabilities. Probabilities are compared by their largest and mean difference.

```sh
python -I fixtures/sortformer/generate_head.py FOLDER MODEL.gguf OUT fixtures/asr/parity_jfk.wav
OCELOTL_SORTFORMER_GGUF=MODEL.gguf OCELOTL_SORTFORMER_HEAD=OUT \
    cargo test --release -p ocelotl-models --lib sortformer_head -- --ignored --nocapture
```

**Before comparing anything else with NeMo, look at the volume.** With `streaming_mode` off,
its `process_signal` scales the audio to a peak of 1 (`x / (max(x) + 1e-3)`), and so does
NeMo-Speech.cpp when it takes a recording in one pass. With it on, as in both of the model
card's presets, neither does, and nor does ocelotl. On the quiet `parity_long_quiet`, NeMo-Speech.cpp
puts a speaker on the other side of 0.5 in 616 of 12,101 frames if only one side is scaled, and
in 2 if both are.
