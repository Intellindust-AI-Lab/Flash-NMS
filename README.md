# Flash-NMS: Dynamic Center Binning for Fast Non-Maximum Suppression

<p align="center">
  <a href="https://xuanlong-yu.github.io/flash-nms/"><img src="https://img.shields.io/badge/Webpage-Flash--NMS-007ec6.svg" alt="Webpage · Flash-NMS"></a>
  <!-- arXiv URL pending -->
  <img src="https://img.shields.io/badge/arXiv-paper-e07035.svg" alt="arXiv paper">
  <a href="./LICENSE.md"><img src="https://img.shields.io/badge/License-Flash--NMS%20License-6aaa22.svg" alt="License · Flash-NMS License"></a>
</p>

Xuanlong Yu and Xi Shen · Intellindust AI Lab

Header-only C++17 hard NMS and linear Soft-NMS for CPUs. The kernels use the standard library and preserve greedy order. Hard and linear suppression now share a center index, compact row links and class lookup. Both accept one flat image with optional class IDs.

[Interactive results](https://xuanlong-yu.github.io/flash-nms/#cpu) · [Step-by-step demo](https://xuanlong-yu.github.io/flash-nms/#demo) · [Build](#build)

## Choose an interface

| Input | Call | Behavior |
| --- | --- | --- |
| Raw rows and class IDs | [`flash::batched_nms(rows, labels, t)`](include/flash_batched.hpp) | Default for latency-sensitive, standard class-aware hard NMS. One ordered output, no coordinate offsets or explicit split and merge. |
| One class, class-agnostic, or already shifted | [`flash::nms(rows, t)`](include/flash_nms.hpp) | One hard NMS call with the supplied coordinates. |
| OpenCV Rect2d reference | `flash::nms<double, true>(rows, t)` | Preserve reference rounding and empty-box behavior. |
| Linear score decay | [`flash::linear(...)`](include/flash_linear.hpp) | Integer rectangles and FP32 scores. Pass one group or pre-shifted coordinates. |
| Linear decay with raw rows and IDs | [`flash::batched_linear(...)`](include/flash_batched_linear.hpp) | One global selection order with within-class decay. |

**Boxes + Class IDs** passes raw coordinates and one ID per row. **Shifted Boxes** encodes each class as a coordinate offset before a single NMS call. Both preserve the original row order. Use the same unbatched API for one class or class-agnostic suppression, without offsets. The **Split** control groups raw boxes by ID, runs Flash-NMS per class and merges the outputs. The **Class** control partitions shifted boxes.

## Results

We evaluated the [benchmark kernels](https://github.com/Intellindust-AI-Lab/Flash-NMS/tree/f3fa351e7fd4c0bd40655afe6dc483d79fbef2a2/include) on cached predictions with one thread per image on five CPUs. The timings and operation counts predate the [FP64 rounding guard](docs/parameter-free.md#numerical-behavior). On EPYC, the original and updated kernels returned identical ordered indices in 1,648,218 paired hard NMS calls across NMS-Bench and YOLOE-26S.

![Hard NMS latency across five CPUs for OpenCV, BOE-NMS and Flash-NMS](docs/speedup.svg)

Each bar shows the arithmetic mean latency in µs per image across five CPUs. Whiskers show the minimum and maximum. Both panels use the same logarithmic scale.

### NMS-Bench

Hard NMS latency in microseconds per image. The 18 COCO and Open Images workloads contribute 273,100 image–model pairs, weighted by image count.

<table>
<thead><tr><th rowspan="2">CPU</th><th colspan="3">Shifted Boxes</th><th colspan="3">Boxes + Class IDs</th></tr>
<tr><th>OpenCV</th><th>BOE-NMS</th><th>Flash-NMS</th><th>OpenCV*</th><th>BOE-NMS</th><th>Flash-NMS</th></tr></thead>
<tbody>
<tr><th>EPYC 7543</th><td>872.34</td><td>189.27</td><td><strong>81.58</strong></td><td>187.76</td><td>186.14</td><td><strong>77.60</strong></td></tr>
<tr><th>Xeon 6226R</th><td>985.13</td><td>219.05</td><td><strong>97.30</strong></td><td>216.56</td><td>205.44</td><td><strong>86.90</strong></td></tr>
<tr><th>Xeon 6426Y</th><td>806.29</td><td>223.01</td><td><strong>94.82</strong></td><td>185.59</td><td>206.07</td><td><strong>89.77</strong></td></tr>
<tr><th>Apple M4</th><td>492.84</td><td>125.54</td><td><strong>34.36</strong></td><td>131.40</td><td>138.52</td><td><strong>39.55</strong></td></tr>
<tr><th>RK3588</th><td>1527.92</td><td>314.64</td><td><strong>141.51</strong></td><td>373.65</td><td>321.86</td><td><strong>119.15</strong></td></tr>
</tbody>
</table>

### OVOD Bench

Hard NMS latency in milliseconds per image. Four equally weighted workloads use the same 4,809 LVIS minival images. YOLOE-v8-S supplies the top 5,000, top 10,000 and full set of up to 30,000 rows. YOLOE-26S supplies up to 1,000. The separate detector study includes OV-DEIM-S, H2-DETR and YOLO26.

On [LVIS minival](results/fixed/lvis.csv), limiting YOLOE-v8-S to the top 5,000 boxes before NMS reduces Fixed AP by only 0.012 points in either layout. For the NMS-free YOLOE-26S head, adding hard NMS at an IoU threshold of 0.85 raises Fixed AP from 20.719 to 22.266 in both layouts.

<table>
<thead><tr><th rowspan="2">CPU</th><th colspan="3">Shifted Boxes</th><th colspan="3">Boxes + Class IDs</th></tr>
<tr><th>OpenCV</th><th>BOE-NMS</th><th>Flash-NMS</th><th>OpenCV*</th><th>BOE-NMS</th><th>Flash-NMS</th></tr></thead>
<tbody>
<tr><th>EPYC 7543</th><td>77.93</td><td>2.02</td><td><strong>0.43</strong></td><td>0.66</td><td>0.95</td><td><strong>0.42</strong></td></tr>
<tr><th>Xeon 6226R</th><td>91.05</td><td>2.24</td><td><strong>0.50</strong></td><td>0.80</td><td>1.23</td><td><strong>0.51</strong></td></tr>
<tr><th>Xeon 6426Y</th><td>76.15</td><td>2.39</td><td><strong>0.50</strong></td><td>0.80</td><td>1.19</td><td><strong>0.51</strong></td></tr>
<tr><th>Apple M4</th><td>48.34</td><td>1.47</td><td><strong>0.35</strong></td><td>0.58</td><td>0.75</td><td><strong>0.33</strong></td></tr>
<tr><th>RK3588</th><td>155.12</td><td>3.18</td><td><strong>0.61</strong></td><td>1.23</td><td>2.04</td><td><strong>0.64</strong></td></tr>
</tbody>
</table>

OpenCV* uses its greedy loop with a binary IoU callback. With explicit IDs, timings include stable partitioning and output restoration for the OpenCV and BOE-NMS adapters. Flash-NMS checks class IDs directly. Compare methods within a layout. Coordinate shifts and OpenCV overlap rounding can change decisions across layouts.

On [VisDrone validation](results/fixed/applications.csv), H2-DETR-S scores 30.27 AP on whole images alone. Merging overlapping crops with IoU gives 32.70 AP, or 33.34 AP with the whole-image detections included.

### Compute and peak storage

For hard NMS with explicit IDs on NMS-Bench, Flash-NMS uses an estimated 37,705 FLOPs per image and 23.03 KiB mean peak heap on EPYC. Running Flash-NMS separately by class uses 32.53 KiB. On OVOD Bench the order reverses, with 140.42 KiB for direct IDs and 133.43 KiB for separate calls. Grouping lets the kernel reuse a smaller workspace. The audit includes live C++ heap allocations for new outputs and excludes prepared inputs, the detector and allocator overhead.

[Linear Soft-NMS](https://xuanlong-yu.github.io/flash-nms/?mode=linear#cpu) on NMS-Bench with explicit IDs (IoU threshold 0.70, score threshold 0.08) takes 3.59 µs per image on EPYC, compared with 10.31 for grouped OpenCV and 12.88 for the BOE-NMS adaptation. It returns the same ordered rows and FP32 scores. Its mean peak is 2.03 KiB.

[Five-CPU summary](results/fixed/summary.csv) · [Grid ablation](results/fixed/ablation.csv) · [Metric definitions](results/fixed/README.md)

### Width and score filtering

On EPYC 7543, we rotate b, b/2, b/4 and 2b on identical inputs in both layouts. At each score floor the four widths return the same ordered indices and linear scores within each layout. On unfiltered NMS-Bench, b/4 narrowly leads b/2 for hard NMS. Half width leads at 0.005 and 0.01. Linear Soft-NMS favors b in all six settings. The score floor changes post-NMS mAP, averaged over 18 workloads at IoU 0.70.

| Rule | No extra filter | Floor 0.005 | Floor 0.01 |
|---|---:|---:|---:|
| Hard NMS | 40.102 | 39.998 | 39.873 |
| Linear Soft-NMS | 40.094 | 39.981 | 39.862 |

![Relative latency by score floor on EPYC](docs/threshold-width.svg)

On YOLOE-v8-S, Top 5k saves about 88% of post-processing time in both layouts at a cost of 0.012 Fixed AP points. Halving b after this step saves less than 2 µs per image. These timings include selection, layout preparation, NMS and index mapping. On YOLOE-26S, 2b beats b by 5.0% with shifted boxes but trails it by 0.7% with explicit IDs.

[Four widths on EPYC](results/fixed/threshold-width.csv) · [Post-NMS accuracy](results/fixed/threshold-accuracy.csv) · [OVOD NMS and total latency](results/fixed/ovod-width.csv)

#### Cross-CPU controls

The default width b comes from the uniform-spacing model. In the separate three-CPU sweep (b through b/8), half width is fastest in 8 of 12 hard NMS settings, and quarter width wins the other four. All three widths beat the separately measured BOE-NMS and OpenCV baselines in each of those settings. Linear Soft-NMS favors b in all six comparisons. At the same 0.08 score floor, the hard NMS advantage of half width shrinks on EPYC and reverses on M4. The score filter changes both candidate count and spatial distribution.

![Width sensitivity across three CPUs and both layouts](docs/bin-width.svg)

Post-NMS mAP at hard NMS IoU 0.70, averaged equally over workloads. Both layouts agree at the precision shown. The main hard NMS results use the original predictions.

| Workloads | Original | Floor 0.01 | Floor 0.08 |
|---|---:|---:|---:|
| COCO (13) | 44.083 | 43.934 | 42.794 |
| Open Images (5) | 29.752 | 29.315 | 26.531 |
| All 18 | 40.102 | 39.873 | 38.277 |

[Width sweep](results/fixed/widths.csv) · [Latency with and without the 0.08 floor](docs/score-floor.svg) · [Accuracy by workload](results/fixed/score-accuracy.csv)

## Global selection and local search

![Two class encodings and the center bin search in Flash-NMS](docs/flash-nms.svg)

In the top row, A and B belong to different classes and both survive. In the bottom row they share a class and overlap at IoU 0.80. At a threshold of 0.70, both Hard search directions keep **A → C → D**. With a score floor of 0.08, Linear lowers B from 0.88 to 0.176 and returns **A → C → D → B**. C shares a storage slot with bin 0 but has zero overlap with A.

Horizontal projection IoU bounds box IoU from above. At threshold 0 < *t* ≤ 1, box *B* can suppress *A* only if

```text
2 |cx(A) - cx(B)| < width(A) (1 - t) / t
```

The [grid](docs/parameter-free.md) derives bin width and slot count from horizontal extent, mean box width, eligible count and IoU threshold. Callers choose the IoU threshold and linear score floor. Neither the grid nor the search direction requires tuning. Collisions only add comparisons. Every suppression still requires an exact IoU test.

- **Hard NMS** indexes survivors for ranked boxes with explicit IDs and sparse ranked shifted boxes when the grid is safe and checks the candidate’s own slot first. Otherwise it indexes live boxes, selects the highest score and removes suppressed boxes. Rect2d compatibility mode always uses the live index.
- **Linear Soft-NMS** builds the grid after filtering and keeps live boxes indexed. Multiplying a score by `1 − IoU` can change the next winner, so it refreshes affected slot maxima after decay.

## Usage and tests

Keep [flash_grid.hpp](include/flash_grid.hpp) beside the algorithm headers. Use one class per call, class offsets or the class-aware API below. No image dimensions are required.

### Hard NMS

```cpp
#include "flash_nms.hpp"
#include <iostream>

int main() {
    std::vector<std::array<float, 5>> boxes = {
        {0, 0, 100, 100, .95f},
        {2, 2, 102, 102, .88f},
        {180, 60, 240, 135, .81f},
        {300, 10, 300, 50, .99f}  // zero width
    };
    for (int id : flash::nms_valid(boxes, .65f))
        std::cout << id << ' ';  // 0 2
}
```

Filter scores first. Pass continuous `[x1, y1, x2, y2, score]` rows without adding 1 to widths or heights. Results are original indices in descending score order. Earlier rows win ties. Only IoU strictly above the threshold suppresses a box.

`nms_valid` drops rows with `x2 <= x1` or `y2 <= y1`. If all rows are valid, it avoids copying. Otherwise it compacts valid rows and restores the original indices. This avoids empty-box full scans in `nms_valid<double, true>`. Use `nms` to keep empty boxes.

<details>
<summary>Precision, tie policies and OpenCV compatibility</summary>

- Use finite float or double inputs with ordered corners, representable areas and unions, and a threshold of the same type in [0, 1]. The default overlap is zero for zero union.
- For unsorted FP64 rows with stable ties, positive scores that round-trip through FP32 use a 64-bit key combining the score and row ID. Only the key changes. Coordinates and IoU stay in FP64. Higher-precision scores keep the full comparison sort.
- The optional third argument `false` uses score-only `std::sort` for NMS-Bench compatibility. The order of equal scores can depend on the standard library.
- For OpenCV 4.5.4 on the benchmark inputs, use `flash::nms<double, true>(boxes, 0.70)`. Widen the same positive FP32 scores supplied to OpenCV into the last column. Use corners that round-trip through `Rect2d`, stable ties, confidence threshold zero, eta 1 and no top-K. The opt-in path reproduces the overlap rounding and empty-box rule. It introduces no OpenCV dependency.

</details>

### Class-aware hard NMS

Both hard NMS interfaces accept a whole image in one call. Use `nms(rows, t)`
when all rows can suppress one another. Use [`batched_nms`](include/flash_batched.hpp)
when suppression must stay within each class or tag. Pass the original
coordinates and one integer ID per row. No grouping, offsets or presort are needed.

```cpp
#include "flash_batched.hpp"

int main() {
    std::vector<std::array<float, 5>> rows{
        {0, 0, 20, 20, .8f}, {0, 0, 20, 20, .9f}, {0, 0, 20, 20, .7f}};
    std::vector<int> labels{2, 7, 2};
    auto ids = flash::batched_nms(rows, labels, .7f);  // {1, 0}
}
```

With one label, both rules reuse their ordinary single-class path. Otherwise they combine the center bin and a hash of the class ID in one circular table. They compare the full IDs before any suppression or decay. A collision can add work but cannot mix classes. The index reads coordinates from the original rows and caches areas. Heads and links use 16 bits through 32,768 indexed rows and 32 bits above that. No buffer scales with the largest ID.

Use the ordinary `nms` interface for class-agnostic suppression or inputs
already separated by offsets. Floating-point offsets can change rounding
near the IoU threshold. The class-aware interface uses the supplied
coordinates and the default hard overlap rule.

### Linear Soft-NMS

```cpp
#include "flash_batched_linear.hpp"

int main() {
    struct Rect { int x, y, width, height; };
    std::vector<Rect> boxes{{0, 0, 100, 100}, {2, 2, 100, 100}, {180, 60, 60, 75}};
    std::vector<float> scores{.95f, .88f, .81f}, updated;
    std::vector<int> ids;
    flash::linear(boxes, scores, updated, .01f, .65f, ids);
    // ids = [0, 2, 1]. updated[k] is the score when ids[k] was selected.
    std::vector<int> labels{0, 1, 0};
    flash::batched_linear(boxes, scores, labels, updated, .01f, .65f, ids);
    // ids = [0, 1, 2]. Box 0 cannot decay box 1 across labels.
}
```

Use integer `x, y, width, height` fields, as in `cv::Rect`. Coordinates, spans and pairwise area sums must fit signed int. Use nonnegative extents, finite scores, a nonnegative score floor, an IoU threshold in [0, 1] and separate output vectors. The optional last argument limits the output count. Zero means unlimited. Keep IEEE floating-point behavior when matching OpenCV.

### Sliced, face and rotated detection

<details>
<summary>Adapters for SAHI, RetinaFace and rotated boxes</summary>

Each call processes one class. Match the source model's score tie order before calling these adapters.

- [Sliced inference](include/flash_ios.hpp) uses `flash::slice_nms(rows, 0.5f, flash::SliceMetric::SahiIoS)` or `SahiIoU` for SAHI 0.9.3. Use `IoS` or `IoU` for inclusive pixel coordinates. Matches at the threshold are suppressed. Indexing the entire horizontal extent handles containment under intersection over smaller area.
- [RetinaFace](include/flash_nms.hpp) uses `flash::nms<float, false, true>(rows, 0.4f)` to count both endpoint pixels. Equality retains the box.
- [Rotated merge](include/flash_rotated.hpp) uses `flash::rotated_presorted(rows, suppresses)` on FP32 rows in descending score order, each containing center x, center y, width, height, angle and score. Supply a predicate taking the kept and current rows, for example a call to MMCV rotated IoU with a positive threshold. The index excludes disjoint enclosing disks before calling the predicate.

</details>

### Build

The C++ decoder and tests need no external libraries.

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Tests compare both index directions, precisions and tie policies against quadratic greedy NMS. They cover class offsets, ring collisions, ties, zero-area boxes, FP64 centers near bin boundaries, threshold equality and fallbacks. Linear tests check IDs and FP32 scores against an exhaustive scan after every update.

## References

- **BOE-NMS** — Si et al. [Accelerating Non-Maximum Suppression: A Graph Theory Perspective](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dcc0ac74ac8b95dc1939804acce0317d-Abstract-Conference.html). NeurIPS 2024.
- **Soft-NMS** — Bodla et al. [Improving Object Detection With One Line of Code](https://openaccess.thecvf.com/content_ICCV_2017/papers/Bodla_Soft-NMS_--_Improving_ICCV_2017_paper.pdf). ICCV 2017.
- **YOLOv8** — Jocher et al. [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/#citations-and-acknowledgments). Official software release, 2023.
- **YOLOE** — Wang et al. [YOLOE: Real-Time Seeing Anything](https://arxiv.org/abs/2503.07465). 2025.

[BibTeX](docs/references.bib) · [NMS-Bench](https://github.com/Yuri3-xr/NMS-Bench/tree/00f60fb01df23e16d7c6fc1f1336fcc66b8a2fa5) · [OpenCV](https://github.com/opencv/opencv/tree/4.5.4) · [COCO API](https://github.com/cocodataset/cocoapi) · [Patrick Hand lettering](https://github.com/google/fonts/tree/main/ofl/patrickhand)

## License

The [Flash-NMS License](./LICENSE.md) permits academic research and other non-commercial uses. Commercial use requires a separate license. Third-party materials remain subject to their respective licenses.
