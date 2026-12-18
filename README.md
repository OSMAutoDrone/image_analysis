# IQA — Image Quality Assessment for aerial imagery

This module sits between image acquisition and orthophoto generation. It looks at
every image coming off a drone flight, says which ones carry a defect, and
optionally repairs the ones that can be repaired.

It is meant to run on the drone's onboard computer, so the operator gets a verdict
on the flight while still on site: if a large share of the images come back blurred
or overexposed, the shutter speed or the flight speed can be adjusted and the flight
redone immediately, instead of discovering the problem back at the office.

Three families of defect are handled, each by its own module:

| Defect | Measured by | Module |
|---|---|---|
| Over/under-exposure | mean luminance | `analyse_tools/IQA_exposition.py` |
| Blur and noise | laplacian variance, Immerkær estimator | `analyse_tools/IQA_frequency.py` |
| Over/under-saturation | mean LAB chroma | `analyse_tools/IQA_saturation.py` |

---

## Quick start

```bash
pip install opencv-python numpy matplotlib

# Analyse a folder and write the corrected images
python IQA.py --input_path ./img/my_flight --output_path ./img/corrected

# Analyse only, no correction, no image written (about twice as fast)
python IQA.py --input_path ./img/my_flight --skip_corrections

# One image, for when the pipeline is called from another script
python IQA.py --input_path ./img/my_flight/DSC_0042.jpg --single_image
```

A CSV report is written in every case, including `--skip_corrections`. It holds one
row per defect: which images carry it, how many, and what share of the set that is.
---

## How the pipeline works

The three stages always run, always in the same order:

```
image ──> exposure ──> frequency ──> saturation ──> defect list + corrected image
```

The order is not arbitrary. **Exposure comes first because the other two measures
depend on luminance.** The variance of the laplacian scales with the square of the
image gain, so a dark image reads as blurred; and scaling channels in BGR can clip,
which shifts the chroma. Normalising the luminance first makes the two later
measures mean what they are supposed to mean.

This has one consequence worth knowing: **the exposure correction runs even in
`--skip_corrections` mode.** The corrected image is thrown away on the way out, but
the frequency and saturation stages still measure the normalised version. Without
that, analysis-only mode over-reports blur and undersaturation. Both modes flag
exactly the same images.

Each stage is independent and reports at most one defect, so an image can come back
with up to three tags, for example `overexposed|blur`.

---

## The three modules

### Exposure — `IQA_exposition.py`

**Detection.** Convert to greyscale and take the mean pixel value. The image is
correctly exposed if that mean falls in **[70, 160]**, below is underexposed, above
is overexposed.

You might expect a black parking lot to trip this, but in practice asphalt sits much
closer to mid-grey than it looks. The one real source of false positives found so far
is **deep water**, which can genuinely be very dark.

**Correction.** Multiply every channel by a factor aimed at the middle of the band:

```
factor = clip(115 / measured_mean, 0.2, 5.0)
```

A ratio rather than an offset, because multiplying preserves the relative contrast
of the scene where adding a constant would flatten it. The factor is clamped so a
nearly black image does not get a huge gain that would only amplify its noise, and
it is re-applied up to three times, since one clipped pass does not always land
inside the band.

### Frequency — `IQA_frequency.py`

This stage covers blur and noise together, because both are, on paper, the same
thing: a change in the image's frequency spectrum. What makes it hard is that a
bright forest canopy naturally carries a lot of high frequency, which is not easy to
tell apart from a noisy parking lot. So each defect gets its own dedicated measure.

**Noise detection** uses the **Immerkær estimator**: a convolution with

```
 1  -2   1
-2   4  -2
 1  -2   1
```

This mask is the outer product of two second derivatives, so it cancels on any
locally flat or linear patch. Image structure leaves almost no response, and what
survives is the noise. Taking the mean absolute response and converting it to a
standard deviation gives a noise sigma in grey levels; above **5.0**, the image is
called noisy.

**Blur detection** uses the **variance of the laplacian**. A second derivative
responds to edges, blurring attenuates them, so the spread of the response collapses
as the image softens. Below **40**, the image is called blurred.

Note the two measures run in opposite directions — noise is tested with `>`, sharpness
with `<`. That is why the function is named `f_sharpness` and not `f_blur`.

**Noise is tested first, and this matters.** Noise drives the laplacian variance *up*,
so a noisy image reads as very sharp and would otherwise fall straight through the
blur test. Measured on the bench:

| | noise sigma | laplacian variance |
|---|---|---|
| blurred | 0.27 – 0.37 | 4 – 35 |
| clean | 0.62 – 3.21 | 111 – 1219 |
| noisy | 7.81 – 16.18 | 1563 – 5704 |

**Correction** is a single 3×3 convolution either way: a sharpening kernel for blur,
a mean kernel for noise.

```
blur -> sharpen          noise -> 3x3 mean
   0  -1   0                1/9  1/9  1/9
  -1   5  -1                1/9  1/9  1/9
   0  -1   0                1/9  1/9  1/9
```

Both kernels sum to 1, so neither changes the mean luminance.

### Saturation — `IQA_saturation.py`

**Detection.** Convert to LAB and take the mean chroma, the distance from the neutral
axis:

```
chroma = mean( sqrt( (a* - 128)^2 + (b* - 128)^2 ) )
```

The band is **[6, 30]**. Below **1.0**, the image is treated as a genuine greyscale
shot rather than a desaturated colour one, and is left alone.

The obvious alternative, HSV saturation, is not usable here: it is defined as
`S = (max - min) / max`, which folds the lightness back into the measure and makes it
strongly correlated with exposure. LAB chroma is a colorimetric distance and does not
have that problem.

**Correction.** Rescale the a\* and b\* channels around the neutral point by a factor
aimed at the middle of the band, clamped to [0.4, 2.5], up to two passes:

```
factor = clip(18 / measured_chroma, 0.4, 2.5)
a*, b* <- (a*, b* - 128) * factor + 128
```

---

## Where the thresholds come from

All six thresholds were set empirically, not chosen by hand. A reference set of
**500 aerial images judged to be of good quality**, sourced from Google Earth within
its terms of use, was measured on each metric, and the band was placed so that every
image between the 10th and 90th percentile passes — for each defect taken
individually.

| Constant | Value | Meaning |
|---|---|---|
| `EXP_LOW` / `EXP_HIGH` | 70 / 160 | acceptable mean luminance |
| `NOISE_SIGMA` | 5.0 | above this, noisy |
| `BLUR_VARIANCE` | 40 | below this, blurred |
| `SAT_LOW` / `SAT_HIGH` | 6.0 / 30.0 | acceptable mean LAB chroma |
| `SAT_GREY` | 1.0 | below this, a real greyscale shot |

---

## Command line

| Flag | Default | Effect |
|---|---|---|
| `--input_path` | `./img/abberations/augmented` | source folder, or an image file with `--single_image` |
| `--output_path` | `./img/corrected` | where corrected images are written |
| `--report_path` | `./resultats_IQA.csv` | CSV report, written in every case |
| `--skip_corrections` | off | analyse only: no correction, no image written |
| `--single_image` | off | treat `--input_path` as one file |

Only images that actually received a correction are written out. A clean image is
reported and left where it is.

---

## Tests and results

### How the benchmark is built

`utils/generate_abberation.py` takes a set of clean aerial images and produces a
labelled benchmark from it. Each source image is assigned exactly one class —
`clean`, `blur`, `noise`, `overexposed`, `underexposed`, `oversaturated`,
`undersaturated` — and degraded accordingly, with a random intensity drawn from a
range chosen to stay within what a real camera plausibly produces.

The classes are dealt round-robin and then shuffled, rather than drawn independently,
so every class ends up within one image of every other and each per-class hit rate
rests on the same sample size. The RNG is seeded, so the whole set is reproducible.

A `manifest.csv` records the ground truth: source file, output file, class, intensity,
and the measured luminance and chroma before and after degradation.

### How it is scored

`utils/evaluate_pipeline.py` runs the pipeline on the whole benchmark and writes a
timestamped folder under `runs/`:

- **`results.csv`** — one row per image: ground truth, prediction, every metric before
  and after, which gate still fails and why
- **`confusion.csv`** — the confusion matrix
- **`summary.txt`** — the per-class table printed in the terminal
- **triptychs** — for every image, a `degraded | corrected | source` strip, filed under
  the outcome it got (`ok`, `ko_detection`, `ko_classification`, `ko_correction`,
  `false_positive`) so a failure can be read by eye, not just by number

Correction success is judged independently: the corrected image is re-measured against
all four gates, rather than trusting what the pipeline reported about itself.

`utils/plot_corrections.py` turns a run into a four-panel before/after chart showing
every image converging toward the tolerance bands.

### Running it

The three scripts resolve their paths against the current working directory, and
`evaluate_pipeline` imports from the project root. They must therefore be run as
modules, from the root of the repository:

```bash
python -m utils.generate_abberation     # build the labelled bench
python -m utils.evaluate_pipeline       # score the pipeline against it
python -m utils.plot_corrections        # chart the most recent run
```

Running `python utils/evaluate_pipeline.py` instead fails with a
`ModuleNotFoundError`, because only the `utils/` folder ends up on the import path.

One external dependency to be aware of: `generate_abberation` reads its clean source
images from `../AI_analysis/data/base/osm/img`, a sibling repository. The path is
hard-coded as `INPUT_DIR` at the top of the file — change it if your source set lives
somewhere else.

### Latest results — 198 images

| Class | n | detected | corrected |
|---|---|---|---|
| clean | 29 | 97 % | 100 % |
| blur | 29 | 86 % | 100 % |
| noise | 28 | 100 % | 100 % |
| overexposed | 28 | 71 % | 100 % |
| underexposed | 28 | 100 % | 100 % |
| oversaturated | 28 | 96 % | 96 % |
| undersaturated | 28 | 89 % | 100 % |
| **total** | **198** | **91 %** | **99 %** |

**The raw 91 % understates the detector**, and it is worth understanding why before
quoting the number. Of the 18 failures, **13 are artifacts of the benchmark, not of
the pipeline**: the generator labelled an image as degraded, but the degradation was
too weak to push the metric past the threshold, so the image genuinely sits inside the
acceptance band and the pipeline is right to call it clean.

The overexposed class shows this clearly. The generator multiplies luminance by a gain
drawn from ×1.40 to ×2.00, but a multiplicative gain only crosses the threshold of 160
if the source is already bright. A source at mean 100 needs ×1.60. Checking every image
in the class, detection follows the rule `gain > 160 / source_mean` **without a single
exception** — one image misses by a thousandth. The detector is doing exactly what it
is specified to do.

On genuinely out-of-band defects, detection is **≈ 97 %**.

The five real errors all come from the same place: **coupling between stages**. A
genuinely blurred but dark image gets brightened first, its laplacian variance rises
past the threshold, and the blur is missed. An extremely oversaturated image clips in
BGR, which pushes its luminance up and makes it read as overexposed. This is the price
of normalising exposure first, and it is a deliberate trade — without it, every dark
image would be reported as blurred.

### Performance

Measured on 1536×1024 images, wall clock with the ~0.19 s interpreter startup
subtracted:

| Mode | per image |
|---|---|
| analysis only (`--skip_corrections`) | ≈ 0.08 s |
| analysis + correction | ≈ 0.13 s |

A full 198-image benchmark run, including writing every triptych, takes about 42 s.

## Known limitations

- **Blur and noise are mutually exclusive.** The frequency stage commits to a single
  label, so an image that is both blurred and noisy — high ISO plus a missed focus —
  is reported as noisy only. Noise raises the laplacian variance enough to hide the
  blur completely.
- **Blur is detected, not really repaired.** Sharpening restores apparent contrast but
  cannot recover destroyed information. Measured against the source image, the
  structural similarity gain for blur is +0.02, against +0.47 for underexposure.
- **Extreme overexposure and oversaturation are unrecoverable.** Once a region clips to
  pure white, there is nothing left to restore. The pipeline will still pull the
  luminance back into band, and may then report the result as desaturated. A flight
  with images in this state has to be redone.
- **Correction is offered as an option, not a default behaviour**, because a learned
  reconstruction model — the only thing that could recover destroyed detail — would
  affect the geolocation accuracy of the pixels downstream.

---

## Onboard integration

A UI is being built so the pipeline can be driven from the drone itself rather than
from a shell. It is an extension of **Rpanion-server**, the companion-computer web
interface, and lives in its own repository:

<https://github.com/OSMAutoDrone/Rpanion-server-OSMAutoDrone>

The operator gets the per-defect counts for the flight straight from the ground
station, which is the whole point of running the analysis on board: the decision to
adjust a setting and fly again has to be made on site, not back at the office.

---

## Repository layout

```
IQA.py                          main pipeline and CLI
analyse_tools/
    IQA_exposition.py           mean luminance: detection + correction
    IQA_frequency.py            blur and noise: detection + correction
    IQA_saturation.py           LAB chroma: detection + correction
utils/
    generate_abberation.py      builds the labelled benchmark
    evaluate_pipeline.py        scores the pipeline against it
    plot_corrections.py         before/after chart for a run
doc/
    notes_IQA.txt               research notes and rejected approaches
    measuring_blur_and_noise.html   illustrated write-up of the two frequency measures
diagramme/                      draw.io architecture diagrams (not tracked)
runs/                           benchmark output (not tracked)
img/                            working images (not tracked)
```

---

## A big thank you to our La Ruche contributors

- Michel Bilodeau
- Élizabeth Harnois
- La menuiserie des Pins Ltée
- Stephane Lemieux
- Carrière Familly
- Dean Di Maulo
- Lara Giusti
- Edda Giusti
- Thomas Martel
- Samuel Carriere
- Lise Janelle
- Carole Suzie Carrière
- Rénald L'Archevêque
- Christine Bilodeau
- Salomé Sabatié
- Maryse Bresse
- Pierre Bombardier
- Bruno Emard
- Christine Bertrand
- Sarah Janelle-Bombardier
