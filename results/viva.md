# Satellite Intel viva preparation

## 1. Why did most comparisons use only one seed?

We used seed 42 to compare four training setups under the same schedule, with and without batch normalization recalibration. We spent the remaining GPU time repeating the two models central to our question under standard transfer. Adding classification beat segmentation alone by 3.62 percentage points at seed 42 and 0.98 at seed 43. The order held, but the size of the gain varied. We cannot claim significance or extend that replication to all three tasks or recalibration.

## 2. Why did the study mix FP32 and FP16?

The source models used automatic mixed precision. The baseline transfer run produced a nonfinite loss, so we used FP32 for both baseline variants and kept it for the seed-43 baseline. The recalibrated three-task run also needed an FP32 retry. The classification pair used mixed precision. The retries completed, but that does not prove precision caused the failures. Precision remains a confound, and repeating the seeds does not remove it. A matched-precision comparison would separate the effects more clearly.

## 3. Why does low early-layer drift fail to guarantee good transfer?

The drift measure compares average channel activations. Two datasets can have similar early responses to texture and color while differing in features useful for crop labels. At seed 42 the cloud pair had the lowest layer-1 drift (0.2184) but reached 8.85% standard South Africa test mIoU. The classification pair had higher early drift (0.7240), the lowest layer-4 drift (0.6635), and the best standard score (9.33%). Layer 4 matched the ranking in these four models, but the middle two distances nearly tied and recalibration changed the order. This is an observation, not a predictive rule.
