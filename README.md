# Measured Sliders

**Fine-Grained Continuous Attribute Control from Differentiable Image Metrics**

Continuous control of measurable image attributes in text-to-image diffusion,
supervised by differentiable image measurements rather than by contrasting text
prompts.

A slider here is a low-rank branch with its own scalar scale, as in prior work.
What differs is what supervises it and what its scale means:

- the training target is a **closed-form differentiable measurement** of the
  image, so an attribute needs no word in order to be controllable;
- the objective is **invariant to each metric's units** — without this the
  large-unit metrics take the whole gradient and the small-unit ones never move;
- the scale is **calibrated in natural-variation units**, so a setting of 1 means
  the same multiple of typical variation on every slider.

The clearest case is lighting direction — which side of the frame the light comes
from. No global tone curve can change it even in principle, since a tone curve is
a pointwise function of pixel value and cannot brighten one side of a frame
relative to the other.

This repository holds the method and its training code. Baseline drivers,
analyses and the evaluation harness live outside it.

---

## The three stages

### 1. Screen — which metrics can be learned at all

Training never decodes through the VAE; every metric is read from a linear
latent→RGB preview. That preview has an error floor, and a metric whose natural
variation falls below it receives a training signal that is mostly preview noise:
the loss can be satisfied on the preview while the true decoded metric does as it
likes.

```bash
python proxy_error_ext.py --img-dir /path/to/generations --n 240
```

Reports, per metric, the preview RMSE against the true decode, the natural
variation, and their ratio. Metrics far below 1 should not be exposed as sliders
through this preview. The check costs about two minutes; a training run costs
forty.

### 2. Train — a unit-invariant multi-attribute objective

```bash
python joint_train.py --model sdxl --sliders K,C,S,L --loss-mode norm \
  --margins 0.15132,0.05169,0.04175,0.01832 \
  --jacobian ../assets/mj_base.json --steps 600 --out-dir runs/canon4
```

`--loss-mode norm` standardises each metric residual by that metric's natural
variation before combining, which makes the objective invariant to rescaling any
metric. `raw` reproduces the naive summation for comparison; `precond` and
`invgrad` are two alternative unit-invariant combiners.

Flags that isolate the parts:

| flag | effect |
|---|---|
| `--lambda-score 0` | drop the text score anchor and train on the metric term alone |
| `--lambda-cb 0` | drop the channel-balance regulariser |
| `--metric-maps` | read each metric from its own fitted preview instead of one shared map |
| `--seed` | training seed |

Sliders are defined in `SLIDER_DEFS` at the top of `joint_train.py`: a prompt
pair for the score anchor, a target margin, and the differentiable metric.
Adding an attribute means adding a metric to `metric_ground.py`, its decoded
counterpart to `attribute_metrics.py`, and one entry there.

### 3. Calibrate — give the scale a meaning

```bash
python match_alpha.py --ckpt runs/canon4/joint.pt --target-spreads 0.6 \
  --out ../assets/matched_alpha_canon4.json
```

Sweeps a ladder, measures the **true decoded** change, and solves for the scale
that moves each metric by a stated multiple of its natural variation,
interpolating on the running maximum so a non-monotone blip cannot produce a
spurious root. Without this the same nominal scale means very different effect
sizes on different sliders.

## Evaluating your own model

```bash
python joint_eval.py --ckpt runs/canon4/joint.pt --matched-alpha ../assets/matched_alpha_canon4.json \
  --alpha-max 1.0 --contents 12 --seeds 0,1 --drift-keys K,S,W,C,T,L
```

Two flags carry the protocol and are worth understanding, because both are part
of the number rather than details of it:

- `--matched-alpha` evaluates every slider at its own calibrated scale, so knobs
  are compared at equal effect size instead of at one shared LoRA scale;
- `--drift-keys` states the set that drift is maximised over. The same slider
  scores several times higher against a conveniently chosen competitor than
  against every other metric at once, so the set has to be declared.

## Files

| file | role |
|---|---|
| `metric_ground.py` | differentiable metrics and the linear latent→RGB preview |
| `attribute_metrics.py` | the same metrics on decoded images, for evaluation |
| `joint_slider.py` | multi-branch LoRA with per-branch scalar scales |
| `joint_train.py` | training |
| `match_alpha.py` | calibration |
| `proxy_error_ext.py` | the pre-training screen |
| `metric_jacobian.py` | natural variation and the metric Gram matrix |
| `joint_eval.py` | cross-effect matrix |
| `probe_*.py`, `sdxl_utils.py` | prompts, embeddings, model paths |
| `prospective_predict.py`, `learned_metric.py` | held-out and CLIP-based metrics |

`assets/` carries the fitted latent→RGB map, measured natural variations, and
calibration files, so stages 2 and 3 can be run without regenerating stage 1.

## Environment

```bash
pip install -r requirements.txt
```

`diffusers 0.35.1` needs a `transformers` that still exports
`FLAX_WEIGHTS_NAME`; a newer one breaks the import, so those two versions move
together.

Weights are loaded from local snapshot directories rather than by repo id,
because we fetch only the fp16 subset and loading by id then fails on an
incomplete snapshot. Point these at your own caches if they are not in the
default location:

```bash
export MS_CACHE=/path/to/huggingface/hub      # default ~/.cache/huggingface/hub
export MS_TORCH_CACHE=/path/to/torch          # default ~/.cache/torch  (DINOv2)
```
