# Adaptive center bins for hard and linear NMS

Both algorithms call the same [grid planner](../include/flash_grid.hpp). It preserves the API, score and tie policy, coordinate convention and suppression threshold. It introduces no detector, dataset or CPU settings. The detector still determines which rows enter NMS. The caller still specifies the IoU threshold.

## One geometric estimate

For a box of horizontal width w and IoU threshold t > 0, a suppressing neighbor must have horizontal IoU above t. Its width is at most w/t. The interval overlap condition therefore puts its center within w(1−t)/(2t) of the query center. Interchanging the two boxes gives the same necessary condition for a query in the other direction.

Let n count eligible rows, E be the span from the leftmost to the rightmost endpoint, and W be the mean **diameter** of these search intervals. Let p = E/n be the average spacing under a uniform model. In continuous coordinates W = mean(w) × (1−t)/t before rounding protection.

- **Labels.** For multiclass inputs with explicit IDs, set E = nW, so p = W. Both rules add the same class hash to the bin number modulo the table size and verify the complete label. The wrappers check for a single label before score filtering. Single-class inputs use the original extent, even when class IDs are supplied. Each list entry refers back to the original coordinates. Signed 16-bit links suffice for up to 32,768 indexed rows, with signed 32-bit links above that.
- **Direction.** W/p estimates the number of centers in a window. For hard NMS, if the input is already in stable greedy order and either W < p or there are multiple explicit labels on a safe grid, stream boxes against previously accepted rows. Otherwise start with all rows and remove the neighbors suppressed by each winner. The streaming search tests the home slot first and stops at the first conflict. Rect2d compatibility uses the live index throughout. Its special treatment of empty rectangles can require testing disjoint boxes.
- **Width.** A bin of width b costs about W/b extra bin probes and b/p extra candidate checks at the boundaries. Minimizing their sum gives b = √(Wp). Limit b to W to avoid wider bins than the typical search interval in sparse inputs. The implementation uses b = min(W, √(Wp)).
- **Slots.** Start from min(n, E/b) to bound initialization and storage. For unsorted FP32 rows with positive scores and stable ties, each selection also scans the slot maxima. Balancing S maxima against about (1 + W/b)n/S visited entries caps the target at √(n(1 + W/b)). Round the resulting target up to a power of two for masked addressing. Each query visits any physical slot at most once.

The uniform model is an estimate. Empty space between classes and strongly clustered boxes can make the estimated density misleading. Each candidate is checked with the original overlap predicate. Collisions can increase work. Worst-case time is quadratic and auxiliary space is linear.

## Numerical behavior

The spatial test widens intervals using t − √ε, where ε is machine epsilon for the overlap comparison precision. Rect2d comparisons round through FP32. The final strict comparison always uses the supplied t. If the widened threshold is nonpositive, the span is degenerate, tiny areas invalidate geometric rejection, or integer indexing would overflow, one live list covers all rows. Inclusive pixels add one to widths and heights after subtraction. A score-only sort is retained when the caller requests unstable ties.

For FP64 hard NMS, the width-based margin can be smaller than the rounding error of a scaled center. This matters for nested boxes only a few floating-point steps wide near a bin boundary. Let c and r be the query center and radius in bin units. Before truncating the endpoints, both search directions add 8 × ε₆₄ × (|c| + r) to r, where ε₆₄ is double-precision machine epsilon. This can visit an extra bin. The bin width, slot count and final IoU comparison stay unchanged.

For unsorted FP64 rows with stable ties, we sort 64-bit keys if each score is positive and exactly representable in FP32. Inverting the score bits orders scores from high to low. The low 32 bits order equal scores by original row. Other FP64 inputs retain the full score precision. Already ranked inputs skip the sort.

## Linear Soft-NMS

Compute n, E and W on the integer rectangles that meet the score floor. A decay can change the next winner even for sorted inputs. Linear therefore always uses the live index and the slot cap for local maxima. Each visited list drops the selected row and scores below the floor, then refreshes its best score and tie rank. The geometry remains fixed. The next selection scans slot maxima, breaking ties by original row order.

## Measurements

The [benchmark results](../results/fixed/) cover both input layouts. The [EPYC ablations](../results/fixed/ablation.csv) compare bin widths and slot counts. Linear Soft-NMS allocates per-row state only after counting eligible rows and needs a source-row map only when filtering removes some rows.
