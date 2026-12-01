# PRDBE-V8 — Single Container Dynamics

Reference implementation of the analysis in *The Single Container Dynamics:
Topological Co-dyeing and Friction within One Functional Container* (PRDBE
series, paper VIII).

**DOI:** [10.5281/zenodo.24706240](https://doi.org/10.5281/zenodo.24706240)


> **Status.** This repository is the reference code for one measurement, not a
> toolbox and not a pipeline you can point at arbitrary data and trust. It
> supports a specific claim: that the relation between two functional fields
> inside one container can be read as the increment of their joint persistent
> homology over the sum of their parts, and that this increment alternates
> between a positive regime (co-dyeing) and a negative one (friction) in a way
> that tracks the phase alignment of the two fields rather than cognitive load.
> It does not claim that the sample sizes involved support population inference,
> and nothing here should be read as such.

## The measurement

For a set of regions Ω inside one time window, build the Vietoris–Rips
filtration on the distance `d = 1 − |r|` truncated at `0.6`, and let
`[b_i, d_i)` be the finite one-dimensional bars of its persistence diagram.

**Topological abundance**

```
A(Ω) = Σ_i (d_i − b_i)                                        (1)
```

**Intra-container relative increment**

```
ΔA_intra = A(Ω_A ∪ Ω_B) − A(Ω_A) − A(Ω_B)                     (2)
```

`ΔA_intra > 0` is co-dyeing: the joint complex carries structure belonging to
neither part alone. `ΔA_intra < 0` is friction: the two fields cut each other's
loops at the shared boundary, and the wholes each had enclosed come apart in the
union. A negative value does **not** mean that loops stopped forming — see
`tau`, mean loop lifetime, which is the measure that separates friction from
topological silence.

Two details matter and are easy to get wrong:

- **Total persistence, not β₁.** β₁ is an integer and one noise loop makes it
  jump; persistence is continuous and discounts short-lived loops by
  construction.
- **Infinite bars are excluded.** A class still alive at the truncation is
  structure the filtration did not resolve, not structure that persisted. It is
  dropped from both `A` and `n₁`.

## Repository layout

```
prdbe/
├── config.py     every parameter, frozen; the only place a setting may change
├── topology.py   windows, filtration, persistence, ΔA_intra
├── stats.py      co-dyeing fraction, synchronisation r, permutation test
├── series.py     BIDS paths, ROI means, detrend/band-pass/GSR/z-score, events
├── atlas.py      Schaefer-400 (7 networks); the background-label trap
└── plots.py      the four panels that recur in the paper
experiments/
├── exp_synthetic_check.py    no data needed; run this first
├── exp_rest_group.py         Figure 1 + permutation test
├── exp_task_single.py        Figure 3, task blocks shaded from events.tsv
└── exp_task_table.py         Table 1 across three tasks
results/
├── figures/                  figures as published
└── tables/task_comparison.csv   Table 1 as published
data/                           where to get the data; nothing is stored here
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

MRI reading needs `nibabel` and `nilearn`; the topology core needs only
`numpy`, `scipy` and `ripser`.

## Quickstart, no data

```bash
python experiments/exp_synthetic_check.py
```

Two checks run. The first is the only one with an analytic answer: under a hard
boundary the joint complex is a disjoint union, so `ΔA_intra` must be exactly
zero, and the script exits non-zero if it is not. The second pushes synthetic
series through the whole chain and writes a four-panel figure. **Its magnitudes
are arbitrary** — the generator is not a model of the brain, and the values it
prints mean nothing beyond "the plumbing works".

## Reproducing the paper

Resting state, nine 7 T runs:

```bash
python experiments/exp_rest_group.py \
    --bids-root /path/to/7t_root \
    --subjects 011 012 013 --runs 01 02 03 \
    --out results
```

Single subject, task, Figure 3:

```bash
python experiments/exp_task_single.py \
    --bids-root /path/to/ds001618 --subject 01 --task autobio --run 01 \
    --out results
```

Three-task table:

```bash
python experiments/exp_task_table.py \
    --bids-root /path/to/ds001618 --subject 01 \
    --tasks autobio self nback --out results
```

## Parameters as published

| quantity | value | note |
| --- | --- | --- |
| parcellation | Schaefer 400, 7 networks | one atlas only; see limits |
| field A | labels containing `Default` | DMN |
| field B | labels containing `Cont` | CEN |
| window | 15 TR | ≈ 35 s at TR 2.34 s |
| step | 3 TR | 80 % overlap, 80 windows per run |
| distance | `1 − abs(r)`, truncated at 0.6 | retains `abs(r) ≥ 0.4` |
| homology | Vietoris–Rips, `maxdim = 1` | computed with Ripser |
| detrend | linear | before filtering |
| band-pass | 0.01–0.1 Hz, Butterworth order 5, zero-phase | |
| global signal | regressed in rest, **not** in task | see below |
| z-score | per region | last step |
| permutations | 1000, window labels shuffled within run | peak and trough |

## Data

Nothing here is redistributed.

- **Task data.** OpenNeuro [`ds001618`](https://openneuro.org/datasets/ds001618)
  (Fuentes-Claramonte et al., *PLoS ONE* 2019). The three tasks are
  autobiographical recall, self/other reflection and n-back working memory. One
  run per task, subject 01, is what the paper's task analysis uses.
- **Resting 7 T data.** Three participants, three runs each. Not public:
  the files are large and the ethics approval does not cover redistribution.
  Available from the author on reasonable request.

`results/` holds the figures and the table exactly as published, so that a
reader can check the code against the paper without downloading any scanner
data.

## Reproducibility notes, including the ugly parts

These are stated here rather than buried, because a reader trying to match the
paper will hit them.

1. **Global signal regression differs between the two datasets.** Resting data
   were regressed against the global mean before z-scoring; task data were not.
   This is an artefact of the two analyses having been run by different scripts,
   not a design decision, and it is reported as a limitation in the paper. It is
   reproduced here on purpose: `FilterConfig.gsr_rest` and `gsr_task` differ.
   Because `ΔA_intra` is a within-window relative quantity it is fairly
   insensitive to the global component, but the absolute levels of the two
   datasets are not strictly comparable, and no claim in the paper rests on
   comparing them.
2. **Parameters were not swept.** 15 TR, 3 TR and 0.6 were taken from common
   practice and never systematically scanned. Whether the sign of `ΔA_intra` is
   robust to them is unknown. This is the most urgent open item, and
   `WindowConfig` exists so that a sweep can be written without touching
   anything else.
3. **One atlas.** Another parcellation would move the boundary between the two
   fields and change absolute `ΔA_intra`. The framework predicts sign structure,
   not magnitudes.
4. **No motion or physiology regression.** Task data especially are exposed to
   motion, which alters the spatial pattern of connectivity and therefore the
   topological quantities.
5. **p-values are permutation p-values** with the `(1 + count) / (1 + n_perm)`
   estimator, so a p of exactly 0 is never reported. With 1000 permutations the
   floor is 0.001, which is why the paper writes `p < 0.010`.
6. **Group claims are run-level claims.** Nine runs, three participants. The
   average is over runs; it is not an estimate of a population mean, and the
   ordering across the three tasks is descriptive, from one participant.
7. **The increment has a structural upward bias, and it is visible in the
   self-check.** Two blocks of 20 regions, correlated by chance inside 15-TR
   windows, already produce enough weak cross-edges to make `A(Ω_A ∪ Ω_B)`
   exceed `A(Ω_A) + A(Ω_B)` in every window. The same arithmetic applies to real
   data. The negative regime reported in the paper therefore survives *against*
   this bias rather than because of it, which is the more interesting half of the
   result; but anyone applying this code elsewhere should establish the sign
   structure of their own null before reading a sign as an effect.

## What this code does not do

It does not compute the cross-container increment `ΔA_inter` of the two-brain
paper (that is V7 and lives in its own repository), it does not implement
anything from the free-energy or Markov-blanket literature, and it does not
contain the silicon-substrate extrapolation of the paper's last discussion
section, which is an argument and not an experiment.

## Citation

```bibtex
@software{zhang2026prdbev8,
  author       = {Zhang, Lei},
  title        = {{PRDBE-V8}: Topological Co-dyeing and Friction within One
                   Functional Container},
  year         = {2026},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.XXXXXXX},
  url          = {https://github.com/dALeiGIT/PRDBE-V8},
  note         = {ORCID: 0009-0001-2956-3494}
}
```

Cite the Zenodo DOI of the release, not the repository URL: the URL can change,
the DOI cannot.

## License

Code under MIT, see `LICENSE`. Figures and the table in `results/` under
CC BY 4.0.
