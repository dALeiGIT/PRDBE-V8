# Data

No imaging data is stored in this repository, and none should be added to it.

## Task data

OpenNeuro [`ds001618`](https://openneuro.org/datasets/ds001618) — Fuentes-Claramonte P,
Martín-Subero M, Salgado-Pineda P, et al. Shared and differential default-mode related
patterns of activity in an autobiographical, a self-referential and an attentional task.
*PLoS ONE*, 2019, 14(1): e0209376.

Thirty-six participants, three tasks (autobiographical recall, self/other reflection,
n-back), BIDS layout. Download with the OpenNeuro CLI or from the web page, then point
`--bids-root` at the dataset directory:

```
ds001618/
└── sub-01/
    └── func/
        ├── sub-01_task-autobio_run-01_bold.nii.gz
        └── sub-01_task-autobio_run-01_events.tsv
```

Reproduce the dataset's own licence and citation terms; they are not ours to relax.

## Resting 7 T data

Three participants, three runs each, TR 2.34 s. Not redistributed: the files are
large and the ethics approval under which they were collected does not cover
public release. Available from the author on reasonable request.

## A trap worth one paragraph

On macOS, downloading the same file twice yields `..._bold.nii.gz 2` alongside the
original. It looks like a BOLD image, `nibabel` refuses it, and the traceback points
at the wrong place. `prdbe.series.resolve_bold` fails early and names the duplicates
instead. The same class of problem appears with `masker.labels_`, where the background
label 0 shifts every column index by one; `prdbe.atlas.field_indices_from_values`
exists so that this cannot happen silently.
