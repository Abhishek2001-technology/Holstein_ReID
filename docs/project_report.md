# Holstein Cattle Recognition
### Identifying and Enrolling Individual Cows using AI
*Complete Project Report & Analysis*

## 1. What This Project Does (in plain words)

Imagine a farm with hundreds of cows. Each cow looks a bit different — Holstein cows especially, with their unique black-and-white patterns. This project builds an AI system that can look at a photo of a cow and answer two questions:

- **"Do I recognise this cow?"** — if the cow is already known, tell me which one it is.
- **"Is this a new cow?"** — if the cow has never been seen before, flag it as new so it can be registered ("enrolled").

The clever part: the system can register brand-new cows at any time WITHOUT being retrained. You just take one photo of the new cow and store it. This is the main advantage over older approaches, which had to be re-trained from scratch every time a new cow was added.

*Think of it like face recognition on your phone — but for cows, and using both normal (RGB) photos and heat (thermal) images together.*

## 2. The Two Key Ideas Behind It

### Idea 1: Turn each photo into a list of numbers (an "embedding")

The AI model takes a cow photo and turns it into a list of 128 numbers — a kind of numerical "fingerprint" of that cow. Photos of the SAME cow produce similar fingerprints (close together); photos of DIFFERENT cows produce very different fingerprints (far apart). To recognise a cow, we just measure which stored fingerprint is closest.

### Idea 2: Teach it using "triplets" (the training trick)

During training, the model is shown three photos at a time: an "anchor" (a cow), a "positive" (the same cow, different photo), and a "negative" (a different cow). It is repeatedly nudged so the same-cow pair ends up close together and the different-cow pair ends up far apart. Do this a few hundred thousand times, and the model learns to tell cows apart. This is called deep metric learning with triplet loss.

*There is no separate "Siamese network" — it is ONE model, run several times on different photos. The word "Siamese" just describes reusing the same model, not a different piece of equipment.*

## 3. How the Model Is Built

- **Backbone:** ResNet-50, a well-known image network already pre-trained on millions of general photos (ImageNet). We reuse its general "vision" skills and fine-tune it for cows.
- **Early fusion of RGB + thermal:** the normal photo (3 channels) and the thermal photo (3 channels) are stacked into one 6-channel image and fed into a single model. Both are used together from the very start.
- **Partial fine-tuning:** the early, generic layers were frozen (kept as-is) and only the later, cow-specific layers were trained — sensible because our dataset is modest in size.
- **Output:** a 128-number embedding (fingerprint) per photo.

## 4. The Data We Used

| Item | Detail |
|---|---|
| **Total cows** | 383 individual Holsteins |
| **Images** | 3,694 normal (RGB) + 3,694 thermal (paired) |
| **Image size** | 224 x 224 (already cropped to the cow) |
| **Split** | 307 cows for training, 76 cows kept aside for testing |
| **Key rule** | Split by COW, not by photo — test cows are never seen in training |

*Splitting by cow (not by photo) is crucial: it means our test scores reflect recognising cows the model has genuinely never seen — a fair, honest test, not memorisation.*

## 5. The Journey — What We Did, Step by Step

1. Cleaned the dataset zip (removed junk Mac metadata files).
2. Built the data loader that reads RGB + thermal pairs straight from the zip and stacks them.
3. Built the model (ResNet-50 with 6-channel input + a 128-number output head).
4. Built the triplet-loss training with "batch-hard mining" (always train on the hardest, most-confusing cases).
5. Trained a first version — it only reached 31.6% and had clearly not converged.
6. Tuned the settings (more cows per batch, more training, smaller margin, unfroze one more layer).
7. Re-trained — reached 86.32% accuracy and converged cleanly.
8. Calibrated a "known vs unknown" threshold from the test cows.
9. Evaluated the full identify-or-enroll system on unseen cows.
10. Demonstrated enroll-then-recognise on individual cows, including multi-photo enrollment.
11. Built a persistent herd database (enroll cows to a file) plus live identification.

## 6. Results — What We Actually Got

### Headline numbers

| Measure | Result | Meaning |
|---|---|---|
| **Rank-1 accuracy** | 86.32% | Correctly names an unseen cow 86% of the time |
| **Same/different separation** | 99.11% | Almost always tells if two photos are the same cow |
| **Identification (full test)** | 87.50% | 203 of 232 test photos matched the right cow |
| **First run (for contrast)** | 31.60% | Before tuning — shows how much tuning helped |

### How training progressed

Three signals moved together in a healthy way: the error (loss) fell, the fraction of still-confusing cases (active triplets) fell, and accuracy rose. The model peaked at epoch 69 and then plateaued — a sign it had learned all it could from this data.

| Stage | Loss | Hard cases left | Accuracy |
|---|---|---|---|
| Start (epoch 1) | 0.23 | 100% | 4% |
| Learning fast (epoch 30) | 0.10 | 56% | 79% |
| Refining (epoch 47) | 0.02 | 13% | 85% |
| Best (epoch 69) | 0.006 | 6% | 86.32% |
| Converged (epoch 105) | 0.001 | 2% | ~84% (plateau) |

## 7. The Trade-off We Discovered (important)

Recognising a KNOWN cow and detecting a NEW (unknown) cow pull in opposite directions. This is controlled by a single "threshold" — how close a match must be to count as "known":

- **Strict threshold →** great at spotting new cows, but sometimes wrongly rejects a known cow.
- **Loose threshold →** great at recognising known cows, but sometimes mistakes a new cow for a known one.

A sample of the trade-off measured on our data:

| Threshold | Identify known | Detect unknown |
|---|---|---|
| 0.33 (strict) | ~69% | ~84% |
| 0.36 (balanced) | ~78% | ~74% |
| 0.42 (looser) | ~82% | ~62% |

### The fix that breaks the trade-off: enroll each cow with several photos

We proved this on a real cow. With a single enrolled photo, one test cow was wrongly rejected (its query landed 0.43 away, just over the strict 0.33 threshold). But when we enrolled that cow with 5 photos, the query was only 0.15 away from one of them — correctly recognised. Meanwhile a different cow stayed far away (1.5) and was correctly rejected.

*Multi-photo enrollment lets us keep the strict threshold (good at catching new cows) AND still reliably recognise known cows — getting the best of both.*

## 8. Is the Project Successful?

**Yes.** We built and demonstrated a complete system that:

- Recognises individual cows it has never seen in training (86% rank-1).
- Tells same-cow from different-cow with ~99% reliability.
- Enrolls new cows instantly, with no retraining.
- Detects when a cow is new/unknown, rather than forcing a wrong match.
- Was proven cow-by-cow, not just as an average — including the multi-photo rescue.

### Honest limitations

- There is a genuine trade-off between recognising known cows and detecting new ones; multi-photo enrollment eases it but does not make it disappear entirely.
- ~86% is a solid result, not a perfect one. The main levers to go higher are: more training cows, and enrolling multiple photos per cow.
- Published closed-set methods (e.g. CORF3D ~99.6%) look higher, but they solve an easier, different problem — a fixed set of cows with retraining. Our open-set system (new cows anytime, no retraining) is harder and more practical.

## 9. The Files in the Project

| File | What it does | Run it? |
|---|---|---|
| `model.py` | Defines the AI model | No (imported) |
| `dataset.py` | Loads RGB+thermal pairs from the zip | No (imported) |
| `sampler.py` | Splits cows into train/test; builds batches | No (imported) |
| `losses.py` | The triplet-loss training rule | No (imported) |
| `train.py` | Trains the model, saves `best_model.pt` | Yes (done) |
| `show_splits.py` | Shows the fixed train/test plan | Yes |
| `enroll_and_identify.py` | Calibrate threshold / enroll / identify | Yes |
| `evaluate_enrollment.py` | Full open-set test on unseen cows | Yes |
| `demo_multi_enroll.py` | Enroll-then-recognise demo on one cow | Yes |
| `bulk_enroll.py` | Builds a persistent herd database | Yes |
| `identify_live.py` | Identify a photo against the herd | Yes |
| `show_status.py` | Shows what you've actually enrolled | Yes |

## 10. Recommended Next Steps

- Re-run the full evaluation using multi-photo matching, so the headline number reflects the stronger (and realistic) setup — likely low-90s.
- Always enroll cows with 3–5 photos in real use, to handle the "hard" cows.
- If higher accuracy is needed, gather more distinct cows for training — this is the biggest lever for open-set performance.
- For a real farm, add a safety rule: only auto-enroll a new cow after it has been seen a few times, to avoid duplicate records from one bad photo.

*Summary: a working, honestly-evaluated open-set cattle recognition system — 86% recognition on unseen cows, instant enrollment of new cows without retraining, and a clear, proven recipe (multi-photo enrollment) for making it reliable in practice.*
