# F5-TTS: fine-tuning and generation results

**Main result:** fine-tuning raised species accuracy from 29% to 44% when generating from the label
alone (real test calls score 77%). The model still does not control call type reliably.

We fine-tuned F5-TTS, a model pretrained on human speech, to generate Taï primate calls from a text
label such as "diana alarm".

## 1. Fine-tuning

| Setting | Value |
|---|---|
| Model | F5-TTS v1 Base, all 337M weights trained |
| Data | MixIT-processed clips: 1,879 train, 404 validation, 403 test (no recording in more than one split) |
| Training | 50 epochs (5,900 steps), batch size 16, learning rate 1e-5, seed 42 |
| Optimizer | 8-bit AdamW, no EMA (to fit in 8 GB of GPU memory) |
| Hardware and time | RTX 4060 laptop (8 GB), 1 h 12 min |

| Epoch | Train loss | Validation loss |
|---|---|---|
| 1 | 1.015 | 0.810 |
| 5 | 0.716 | 0.757 |
| 10 | 0.686 | 0.752 |
| 20 | 0.678 | 0.749 |
| 30 | 0.657 | 0.746 |
| **36 (best, used below)** | **0.657** | **0.742** |
| 40 | 0.644 | 0.743 |
| 50 | 0.642 | 0.745 |

Validation loss improved little after about epoch 20.

## 2. Generation

Each run has 80 calls: 10 species/call-type pairs × 8 calls, with one random seed. The AVEX
classifiers check whether each call is recognised as the requested species and call type.

- **`none` mode:** the model gets only the label.
- **`clip` mode:** the model also gets a real training call and continues it. Only the new part is scored.

| | Species accuracy | Species macro-F1 | Call-type accuracy | Call-type macro-F1 |
|---|---|---|---|---|
| Original, `none` | 29% | 0.16 | 60% | 0.15 |
| **Fine-tuned, `none`** | **44%** | **0.34** | **58%** | **0.21** |
| Original, `clip` | 23% | 0.16 | 59% | 0.19 |
| **Fine-tuned, `clip`** | **39%** | **0.32** | **61%** | **0.30** |
| *Real test calls (reference)* | *77%* | *0.79* | *85%* | *0.58* |

The reference uses up to 8 real test calls for each of the same pairs (62 calls in total).

### Results by pair (`none` mode)

Number of calls recognised correctly:

| Pair | Species: original | Species: fine-tuned | Species: real | Call type: original | Call type: fine-tuned | Call type: real |
|---|---|---|---|---|---|---|
| Atys, Alarm | 2/8 | 5/8 | 5/8 | 8/8 | 8/8 | 8/8 |
| Atys, Watch Call | 0/8 | 6/8 | 3/5 | 0/8 | 0/8 | 1/5 |
| Badius, Alarm | 2/8 | 0/8 | 0/3 | 8/8 | 7/8 | 3/3 |
| Badius, Copulation | 0/8 | 2/8 | 5/8 | 0/8 | 0/8 | 5/8 |
| Campbelli, Alarm | 1/8 | 5/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| Diana, Alarm | 7/8 | 6/8 | 6/8 | 8/8 | 7/8 | 8/8 |
| Diana, Contact | 6/8 | 4/8 | 8/8 | 0/8 | 2/8 | 8/8 |
| Diana, Trill | 5/8 | 6/8 | 1/2 | 0/8 | 0/8 | 0/2 |
| Petaurista, Alarm | 0/8 | 0/8 | 6/6 | 8/8 | 7/8 | 6/6 |
| Polykomus, Alarm | 0/8 | 1/8 | 6/6 | 8/8 | 7/8 | 6/6 |
| **Total** | **23/80** | **35/80** | **48/62** | **48/80** | **46/80** | **53/62** |

## 3. What the results show

- **Species control improved in both modes.** In `none` mode, Atys and Campbelli improved most.
  Petaurista, Polykomus and Badius remain poor.
- **Call-type control is still weak.** 60% of the requested calls are alarms, so always answering
  "Alarm" scores 60%. Macro-F1 is therefore more informative than accuracy here.
- **Adding a real call did not help species accuracy.** It was lower in `clip` mode than in `none`
  mode for both models.

## 4. Limitations

- **Small sample:** 8 calls per pair and one seed, so small differences are not meaningful.
- **Near-silent outputs:** 9 of 80 original and 7 of 80 fine-tuned `clip` calls are almost silent.
- **Imperfect classifier:** AVEX also fails on some real calls (e.g. Badius alarms, 0/3 for species).
- **Not yet checked:** how the calls sound to a listener, and whether the model copies training calls.

## 5. Possible next steps

1. Tune the guidance strength, which sets how strongly the model follows the label (no retraining).
2. Replace the text labels with learned species and call-type embeddings, then retrain. F5-TTS
   currently reads the labels as English text.
3. Repeat the evaluation with more calls per pair and several seeds.
4. Compare with VampNet, TangoFlux and the DiT.
