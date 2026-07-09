# How the Cattle Recognition System Works
### A Plain-Language Guide to Every Concept
*Training, embeddings, iterations, active triplets, enrollment — explained simply*

This guide explains how the system works, concept by concept, in the order things actually happen. It is written to be re-read whenever a piece feels fuzzy. Each section answers one question.

## 1. The Big Picture

The system looks at a cow photo and answers: "Which cow is this?" or "Is this a new cow?" It does this using both a normal (RGB) photo and a heat (thermal) photo of each cow, combined.

It works in two big phases:

- **Training** (done once) — teaches the model to turn any cow photo into a meaningful set of numbers.
- **Enrollment & Identification** (done anytime after) — registers new cows and recognises them, with no retraining.

## 2. Embeddings — Turning a Photo into Numbers

The model turns each photo into a list of 128 numbers. This list is called an **embedding** — a numerical "fingerprint" of that photo.

- Photos of the same cow produce similar fingerprints (close together).
- Photos of different cows produce different fingerprints (far apart).

To recognise a cow, the system just measures which stored fingerprint is closest to the new photo's fingerprint. The 128 numbers have no individual human meaning — only together, compared by distance, do they represent identity.

*Analogy: think of the embedding as a point on a map. Same-cow photos land in the same neighbourhood; different cows land in different neighbourhoods. Recognition = "which known point is nearest?"*

## 3. There Is Only ONE Model

The whole system uses one ResNet-50 network. It is run many times (once per photo), but it is always the same single network with the same weights. Running the same model on several photos is what the word "Siamese" refers to — not a second network.

Every photo goes through this one model so that all embeddings live in the same space and can be compared by distance. That is why one shared model is essential.

## 4. How Training Works (Step by Step)

Training happens in small cycles. Each cycle processes one batch of images.

**What is a batch?**
A batch = 16 cows × 4 photos each = 64 images. This structure guarantees each batch has same-cow pairs (to pull together) and different-cow pairs (to push apart).

**What is one iteration?**
One iteration = processing one batch: the 64 images go in, the model produces embeddings, an error is measured, and the model's weights are nudged. 150 iterations = 150 batches = one epoch.

| Term | Meaning |
|---|---|
| Iteration | One batch (64 images) processed + one weight update |
| Epoch | 150 iterations (one full training "session") |
| Full training | ~105 epochs × 150 = ~15,750 iterations |

The training cycle (repeats ~15,750 times):

```
64 images -> ONE model -> 64 embeddings (each 128 numbers)
   | measure distances between all 64
   | find hardest cases + compute error (loss)
   | backpropagation -> nudge the weights a tiny bit
   | next batch, repeat
```

## 5. What Happens After Embeddings (During Training)

Once the 64 embeddings exist in a batch, here is the exact chain:

- **Distance matrix:** measure the distance between every pair of the 64 embeddings (a 64×64 grid).
- **Anchor:** each image takes a turn as the "anchor" (the reference photo we measure from).
- **Hardest positive:** for each anchor, the same-cow photo that is farthest (worst-recognised).
- **Hardest negative:** for each anchor, the different-cow photo that is closest (most confusable).
- **Loss:** combine these with the margin into one error number.

**What is the margin?**
The margin (set to 0.2) is a fixed number you choose, not a measurement. It is the required gap: a different cow must be at least 0.2 farther than the same cow, or the model is penalised. It forces a safety buffer so cows are separated by a clear distance, not a razor-thin one.

## 6. Active Triplets — The Learning Signal

An **active triplet** is a case the model is still getting wrong (the gap is smaller than the margin). The percentage of active triplets tells you how much the model still has to learn.

| Epoch | Active triplets | Meaning |
|---|---|---|
| 1 | 100% | Model fails almost every hard case |
| 30 | 56% | Learning — about half solved |
| 47 | 13% | Most cases solved |
| 69 | 6% | Nearly everything solved |
| 105 | 2% | Only the genuinely hardest cases left |

The drop from 100% to 2% IS the learning. It means the model went from failing almost every hard case to solving 98% of even its hardest ones. In the earlier failed run, this number never dropped — and that run stalled at 31%. So a falling active-triplet % is exactly what you want to see.

## 7. Why Train at All, if We Just Measure Distance?

This is the most important idea. Identification is "just" measuring distance — but distance is only meaningful because training arranged the embeddings to make it meaningful.

- **Before training:** photos land randomly. Distance tells you nothing (same cow might be far, different cows might be close).
- **After training:** same-cow photos are pulled close, different-cow photos pushed far. Now distance tells you identity.

*Analogy: embeddings are books, distance is "find the nearest book," and training is organising the shelves. On randomly-stacked shelves, "nearest book" is useless. Only after organising does it reliably return a related book. Finding is easy; organising is the hard, valuable part — and that is what training does.*

Proof from your own results: accuracy went from 4% (barely trained) to 86% (trained) using the same distance calculation. The only thing that changed was the embeddings — which training reshaped.

## 8. Enrollment — Adding a Cow

Enrollment is the simplest operation. To register a cow:

```
cow photo -> the trained model -> 128-number embedding -> saved to enrolled_cows.json
```

That's it. No training, no comparison — just "make the fingerprint and file it." A couple of seconds.

This is the big advantage. Because the model already knows how to make good fingerprints, a new cow needs only one or a few photos — no retraining. Old classifier-style systems would need to retrain the whole model for every new cow. Yours adds a cow in seconds.

This is also why the system is called **few-shot** (or one-shot): a new cow is learned from just a few (or one) photos, at enrollment time.

## 9. Identification — Recognising a Cow

```
query photo -> model -> embedding
   | measure distance to every stored embedding
   | find the nearest one
   | is it closer than the threshold?

YES -> "it's cow X"      NO -> "UNKNOWN, enroll it"
```

**What is the threshold, and how is it set?**
The threshold (0.3328) is the cut-off between "known" and "unknown." It is measured, not guessed. The calibrate step looked at your test cows and found:

- Same-cow photos land about 0.374 apart (close)
- Different cows land about 1.384 apart (far)
- The best dividing line between them is 0.3328 (separates 99% correctly)

## 10. Multi-Photo Enrollment — Why It Matters

Different photos of the same cow vary (angle, light, mud). A single stored photo can be far from a new photo by chance. Enrolling with several photos gives the new photo more chances to be close to at least one stored view.

Proven on cow 0513: with one stored photo, a new photo was 0.43 away (missed). With five stored photos, it was 0.15 from one of them (correctly identified). A different cow stayed far away (1.46) and was correctly rejected. **Recommendation: enroll 3–5 photos per cow.**

## 11. Quick Glossary

| Term | Simple meaning |
|---|---|
| Embedding | 128-number fingerprint of one photo |
| ResNet-50 | The one AI model that makes embeddings |
| Batch | 64 images (16 cows × 4 photos) processed together |
| Iteration | Processing one batch + one weight update |
| Epoch | 150 iterations (one training session) |
| Anchor | The current reference photo being measured from |
| Margin | Fixed required gap (0.2) between same/different cows |
| Active triplet | A case the model still gets wrong; should fall over time |
| Loss | The error number; falls as the model improves |
| Backpropagation | Working out how to nudge each weight to reduce error |
| Threshold | Cut-off (0.3328) for "known" vs "unknown" |
| Enrollment | Saving a cow's embedding so it can be recognised later |
| Few-shot / one-shot | Learning a new cow from a few / one photo, no retraining |

**In one sentence:** the model is trained (once) to turn cow photos into meaningful fingerprints; after that, recognising or adding cows is just making a fingerprint and comparing distances — which works only because training carefully arranged those fingerprints so that distance equals identity.
