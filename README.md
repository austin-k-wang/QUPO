<div align="center">

# Do Visual RL Gains Scale at Test Time? A Quantile View of Post-Training

**Austin Wang** · **Lexing Ying**

**ByteDance Seed**

[![arXiv](https://img.shields.io/badge/arXiv-2611.02366-b31b1b.svg)](https://arxiv.org/pdf/2611.02366) [![Models](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow.svg)](https://huggingface.co/collections/austin-k-wang/qupo-models)

</div>

---

This release contains the SD3.5-M implementation of QUPO training and the
Best-of-N evaluation pipelines used in the paper.

## SD3.5-M setup

Linux, NVIDIA GPUs, and a CUDA driver compatible with PyTorch 2.6 are
required. From the repository root:

```bash
cd sd35m
conda create -n qupo-sd35m python=3.10.16 -y
conda activate qupo-sd35m
pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0
pip install -e .
huggingface-cli login
```

Training uses `stabilityai/stable-diffusion-3.5-medium`. Accept its Hugging Face
license before authenticating. If CUDA 12.4 is unsuitable for your driver,
install the equivalent PyTorch 2.6 wheel from the
[official selector](https://pytorch.org/get-started/locally/) before
`pip install -e .`.

## QUPO training

The only released QUPO entrypoint is GenEval. Its defaults match the best run
reported in the paper:

- `alpha=-0.5`, `T=16`, and unnormalized utility weights;
- 24 rollouts per prompt and 48 prompt groups (1,152 images) per epoch;
- learning rate `3e-4`, KL coefficient `beta=0.04`, and 10 sampling steps.

The schedule is world-size aware. Launches with 8, 16, 32, or 64 GPUs preserve
the same number of prompt groups; incompatible layouts fail before model
loading. The paper run used 32 GPUs.

### GenEval reward server

The reward is provided by the separate public
[reward-server](https://github.com/yifan123/reward-server). Install it in its
own environment by following that repository's GenEval instructions, configure
its Mask2Former model/config paths, and verify it before training:

```bash
gunicorn "app_geneval:create_app()"
python test/test_geneval.py
```

The default endpoint is local:

```bash
export GENEVAL_REWARD_URL=http://127.0.0.1:18085
```

Run one server on every training node when using a loopback address. To use a
shared service instead, set `GENEVAL_REWARD_URL` to its reachable URL.

### Launch

Weights & Biases defaults to offline mode. A complete 8-GPU launch is:

```bash
conda activate qupo-sd35m
export WANDB_MODE=offline
export GENEVAL_REWARD_URL=http://127.0.0.1:18085

accelerate launch --num_processes 8 scripts/train_sd3.py \
  --config config/qupo.py:geneval_sd3_qupo \
  --config.save_dir=logs/geneval/qupo-alpha-neg0p5-T16
```

For the paper's 4-node, 32-GPU layout, run the following on each 8-GPU node
with the node-specific `MACHINE_RANK`:

```bash
accelerate launch --multi_gpu \
  --num_machines 4 --num_processes 32 \
  --machine_rank "$MACHINE_RANK" \
  --main_process_ip "$MASTER_ADDR" \
  --main_process_port "$MASTER_PORT" \
  scripts/train_sd3.py \
  --config config/qupo.py:geneval_sd3_qupo \
  --config.save_dir=logs/geneval/qupo-alpha-neg0p5-T16
```

Set `WANDB_MODE=online`, optionally set `WANDB_PROJECT`, and run `wandb login`
to enable online tracking. Checkpoints are written to
`<save_dir>/checkpoints/checkpoint-N`. Serialization is staged under
`/tmp/qupo-checkpoints`; set `CHECKPOINT_STAGING_DIR` when that filesystem is
too small. To validate checkpointing after one full epoch, add
`--config.num_epochs=1 --config.save_freq=1 --config.eval_freq=1`.

## Best-of-N evaluation

Every benchmark runner has three stages:

1. `generate` creates deterministic SD3.5-M samples.
2. `evaluate` scores every generated image once.
3. `analyze` computes paired Best-of-N U-statistics and bootstrap intervals.

Run all commands below from `sd35m/`. Use identical model revisions, sampling
settings, and sample counts for the two conditions. The paper uses 128 samples
per prompt:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export BASE_MODEL=stabilityai/stable-diffusion-3.5-medium
export CANDIDATE_ADAPTER=/path/to/adapter-or-checkpoint
export GENERATION_PROCESSES=8
export EVALUATION_PROCESSES=8
export SAMPLES_PER_PROMPT=128
```

`CANDIDATE_ADAPTER` must be a PEFT LoRA directory containing
`adapter_config.json` and `adapter_model.safetensors`, or a Hugging Face model
ID with the same files. A training checkpoint's adapter is under
`checkpoint-N/lora/`.

Generation uses the `qupo-sd35m` environment created above. GenEval2 and
ConceptMix share a Qwen3-VL scoring environment:

```bash
conda create -n qupo-qwen python=3.10.16 -y
conda activate qupo-qwen
pip install --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.7.1 torchvision==0.22.1
pip install accelerate==1.4.0 matplotlib==3.10.0 numpy==1.26.4 \
  pandas==2.2.3 pillow==10.4.0 scipy==1.15.2 sentencepiece==0.2.0 \
  tqdm==4.67.1 transformers==4.57.0

export QWEN_MODEL=Qwen/Qwen3-VL-8B-Instruct
export QWEN_REVISION=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
```

Use a PyTorch wheel index compatible with your CUDA driver if CUDA 12.6 is not
available. Keep Qwen scoring separate from `qupo-sd35m`: generation pins an
older Transformers release that does not contain Qwen3-VL.

### GenEval2

```bash
mkdir -p third_party
git clone https://github.com/facebookresearch/GenEval2.git third_party/GenEval2
git -C third_party/GenEval2 checkout a6e82d2289e8d418f27f0adee77908b07060eea3

conda activate qupo-sd35m
accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/tts_scaling/run.py generate \
  --condition base \
  --base-model "$BASE_MODEL" \
  --benchmark-data third_party/GenEval2/geneval2_data.jsonl \
  --output-dir outputs/geneval2/base/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/tts_scaling/run.py generate \
  --condition candidate \
  --base-model "$BASE_MODEL" \
  --adapter "$CANDIDATE_ADAPTER" \
  --benchmark-data third_party/GenEval2/geneval2_data.jsonl \
  --output-dir outputs/geneval2/candidate/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

conda activate qupo-qwen
accelerate launch --num_processes "$EVALUATION_PROCESSES" \
  experiments/tts_scaling/run.py evaluate \
  --generation-dir outputs/geneval2/base/generations \
  --benchmark-data third_party/GenEval2/geneval2_data.jsonl \
  --output-dir outputs/geneval2/base/scores \
  --qwen-model "$QWEN_MODEL" \
  --qwen-revision "$QWEN_REVISION"

accelerate launch --num_processes "$EVALUATION_PROCESSES" \
  experiments/tts_scaling/run.py evaluate \
  --generation-dir outputs/geneval2/candidate/generations \
  --benchmark-data third_party/GenEval2/geneval2_data.jsonl \
  --output-dir outputs/geneval2/candidate/scores \
  --qwen-model "$QWEN_MODEL" \
  --qwen-revision "$QWEN_REVISION"

python experiments/tts_scaling/run.py analyze \
  --base-scores outputs/geneval2/base/scores/scores.jsonl \
  --candidate-scores outputs/geneval2/candidate/scores/scores.jsonl \
  --output-dir outputs/geneval2/analysis \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"
```

The optional `verify` subcommand compares one generated score with an official
GenEval2 score. Run `python experiments/tts_scaling/run.py verify --help` for
its two score-file inputs and prompt/sample selectors.

### ConceptMix

```bash
git clone https://github.com/princetonvisualai/ConceptMix.git \
  third_party/ConceptMix
git -C third_party/ConceptMix checkout d0113e15d0b1c9fad027f632c6fb42807d3a5184

conda activate qupo-sd35m
accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/conceptmix_tts/run.py generate \
  --condition base \
  --base-model "$BASE_MODEL" \
  --benchmark-dir third_party/ConceptMix/sentence_collection \
  --output-dir outputs/conceptmix/base/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/conceptmix_tts/run.py generate \
  --condition candidate \
  --base-model "$BASE_MODEL" \
  --adapter "$CANDIDATE_ADAPTER" \
  --benchmark-dir third_party/ConceptMix/sentence_collection \
  --output-dir outputs/conceptmix/candidate/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

conda activate qupo-qwen
accelerate launch --num_processes "$EVALUATION_PROCESSES" \
  experiments/conceptmix_tts/run.py evaluate \
  --generation-dir outputs/conceptmix/base/generations \
  --benchmark-dir third_party/ConceptMix/sentence_collection \
  --output-dir outputs/conceptmix/base/scores \
  --qwen-model "$QWEN_MODEL" \
  --qwen-revision "$QWEN_REVISION"

accelerate launch --num_processes "$EVALUATION_PROCESSES" \
  experiments/conceptmix_tts/run.py evaluate \
  --generation-dir outputs/conceptmix/candidate/generations \
  --benchmark-dir third_party/ConceptMix/sentence_collection \
  --output-dir outputs/conceptmix/candidate/scores \
  --qwen-model "$QWEN_MODEL" \
  --qwen-revision "$QWEN_REVISION"

python experiments/conceptmix_tts/run.py analyze \
  --base-scores outputs/conceptmix/base/scores/scores.jsonl \
  --candidate-scores outputs/conceptmix/candidate/scores/scores.jsonl \
  --output-dir outputs/conceptmix/analysis \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"
```

ConceptMix generation uses guidance scale 4.5 by default; override it with
`--guidance-scale` for both conditions when evaluating another setting.

### Parti Prompts

The 1,632 prompts used in the paper are included at
`dataset/parti-prompts/parti-prompts.tsv`. Its three reward models use a
separate scoring environment:

```bash
conda create -n qupo-parti python=3.10.16 -y
conda activate qupo-parti
pip install --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.7.1 torchvision==0.22.1
pip install \
  "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
pip install accelerate==1.4.0 diffusers==0.33.1 hpsv2==1.2.0 \
  image-reward==1.5 matplotlib==3.10.0 numpy==1.26.4 pandas==2.2.3 \
  pillow==10.4.0 scipy==1.15.2 seaborn==0.13.2 tqdm==4.67.1 \
  transformers==4.46.3

# hpsv2 1.2.0 omits this tokenizer asset from its wheel.
python - <<'PY'
import shutil
from pathlib import Path
import clip
import hpsv2

source = Path(clip.__file__).resolve().parent / "bpe_simple_vocab_16e6.txt.gz"
destination = (
    Path(hpsv2.__file__).resolve().parent
    / "src"
    / "open_clip"
    / source.name
)
shutil.copy2(source, destination)
PY
```

Download the pinned scorer assets:

```bash
export MODEL_ROOT="$PWD/third_party/eval_models"
mkdir -p "$MODEL_ROOT"
huggingface-cli download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --revision 1c2b8495b28150b8a4922ee1c8edee224c284c0c \
  --local-dir "$MODEL_ROOT/pickscore-processor"
huggingface-cli download yuvalkirstain/PickScore_v1 \
  --revision a4e4367c6dfa7288a00c550414478f865b875800 \
  --local-dir "$MODEL_ROOT/pickscore"
huggingface-cli download zai-org/ImageReward \
  --revision 5736be03b2652728fb87788c9797b0570450ab72 \
  --local-dir "$MODEL_ROOT/image-reward"
huggingface-cli download google-bert/bert-base-uncased \
  --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \
  --local-dir "$MODEL_ROOT/bert-base-uncased"
huggingface-cli download xswu/HPSv2-v2.1 \
  --revision 697403c78157020a1ae59d23f111aa58ced35b0a \
  --local-dir "$MODEL_ROOT/hpsv2"
```

Then generate, score, and analyze:

```bash
conda activate qupo-sd35m
accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/parti_prompts_tts/run.py generate \
  --condition base \
  --base-model "$BASE_MODEL" \
  --output-dir outputs/parti/base/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/parti_prompts_tts/run.py generate \
  --condition candidate \
  --base-model "$BASE_MODEL" \
  --adapter "$CANDIDATE_ADAPTER" \
  --output-dir outputs/parti/candidate/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

conda activate qupo-parti
accelerate launch --num_processes "$EVALUATION_PROCESSES" \
  experiments/parti_prompts_tts/run.py evaluate \
  --generation-dir outputs/parti/base/generations \
  --output-dir outputs/parti/base/scores \
  --pickscore-processor "$MODEL_ROOT/pickscore-processor" \
  --pickscore-model "$MODEL_ROOT/pickscore" \
  --imagereward-checkpoint "$MODEL_ROOT/image-reward/ImageReward.pt" \
  --imagereward-med-config "$MODEL_ROOT/image-reward/med_config.json" \
  --imagereward-bert-tokenizer "$MODEL_ROOT/bert-base-uncased" \
  --hpsv2-checkpoint "$MODEL_ROOT/hpsv2/HPS_v2.1_compressed.pt"

accelerate launch --num_processes "$EVALUATION_PROCESSES" \
  experiments/parti_prompts_tts/run.py evaluate \
  --generation-dir outputs/parti/candidate/generations \
  --output-dir outputs/parti/candidate/scores \
  --pickscore-processor "$MODEL_ROOT/pickscore-processor" \
  --pickscore-model "$MODEL_ROOT/pickscore" \
  --imagereward-checkpoint "$MODEL_ROOT/image-reward/ImageReward.pt" \
  --imagereward-med-config "$MODEL_ROOT/image-reward/med_config.json" \
  --imagereward-bert-tokenizer "$MODEL_ROOT/bert-base-uncased" \
  --hpsv2-checkpoint "$MODEL_ROOT/hpsv2/HPS_v2.1_compressed.pt"

python experiments/parti_prompts_tts/run.py analyze \
  --base-scores outputs/parti/base/scores/scores.jsonl \
  --candidate-scores outputs/parti/candidate/scores/scores.jsonl \
  --output-dir outputs/parti/analysis \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"
```

### TextInVision

The held-out 800-prompt split and its provenance manifest are included under
`dataset/textinvision/`. Add the OCR dependencies to the generation environment:

```bash
conda activate qupo-sd35m
pip install paddlepaddle==2.6.2 paddleocr==2.9.1 \
  python-Levenshtein==0.27.1
```

PaddleOCR downloads its English OCR weights on first use, so the first scoring
run requires network access or a pre-populated PaddleOCR cache.

```bash
accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/ocr_textinvision_tts/run.py generate \
  --condition base \
  --base-model "$BASE_MODEL" \
  --output-dir outputs/textinvision/base/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

accelerate launch --num_processes "$GENERATION_PROCESSES" \
  experiments/ocr_textinvision_tts/run.py generate \
  --condition candidate \
  --base-model "$BASE_MODEL" \
  --adapter "$CANDIDATE_ADAPTER" \
  --output-dir outputs/textinvision/candidate/generations \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"

python experiments/ocr_textinvision_tts/run.py evaluate \
  --generation-dir outputs/textinvision/base/generations \
  --output-dir outputs/textinvision/base/scores

python experiments/ocr_textinvision_tts/run.py evaluate \
  --generation-dir outputs/textinvision/candidate/generations \
  --output-dir outputs/textinvision/candidate/scores

python experiments/ocr_textinvision_tts/run.py analyze \
  --base-scores outputs/textinvision/base/scores/scores.jsonl \
  --candidate-scores outputs/textinvision/candidate/scores/scores.jsonl \
  --output-dir outputs/textinvision/analysis \
  --samples-per-prompt "$SAMPLES_PER_PROMPT"
```

OCR defaults to CPU. Use `accelerate launch --cpu --num_processes N` instead
of `python` to distribute scoring across CPU processes, or install a compatible
Paddle GPU build and pass `--ocr-use-gpu`.

### Smoke runs

For a quick pipeline check on GenEval2, Parti Prompts, or TextInVision, add
`--prompt-limit 2` and `--samples-per-prompt 2` to generation, use the same
prompt limit for evaluation, and use `--bootstrap-replicates 20` for analysis.
For ConceptMix, add `--k-values 1 --prompts-per-k 2` to generation and
evaluation instead. In every case, pass `--samples-per-prompt 2` to analysis.
Use fresh output directories when changing any setting; each runner records
and validates its run manifest.

## Outputs

Training writes logs and checkpoints under `sd35m/logs/`. Evaluation runners
write images, score JSONL files, CSV metrics, manifests, and plots beneath the
requested output directory. Generated artifacts and model weights are ignored
by Git and are not part of this source release.

## Attribution

The SD3.5-M training implementation is derived from
[FlowGRPO](https://github.com/yifan123/flow_grpo) and retains its MIT license
and copyright notice. See `NOTICE` for third-party code and benchmark
provenance.

## Citation

```bibtex
@article{wang2026visual,
  title={Do Visual RL Gains Scale at Test Time? A Quantile View of Post-Training},
  author={Wang, Austin and Ying, Lexing},
  journal={arXiv preprint arXiv:2611.02366},
  year={2026}
}
```
