# VampNet: fine-tuning and generation results

**Main result:** fine-tuning raised species accuracy from 18% to 35% when generating without a real
call as a prompt (real test calls score 77%). The model still does not control call type reliably.

We fine-tuned VampNet, a model pretrained on music, to generate Taï primate calls from a species and
call-type label.

## 1. Fine-tuning

VampNet represents audio as tokens (using the LAC codec) and generates a call by filling in masked
tokens. It was fine-tuned in two stages:

| Stage | What it learns |
|---|---|
| 1. Coarse | The main structure of the sound (codebooks 0–3) |
| 2. Coarse-to-fine (c2f) | The finer detail (codebooks 4–13) |

The original VampNet has no label input, so we added one for species and call type. It is learned
during fine-tuning.

> **To complete:** training settings, duration and losses for both stages. They are in
> `metrics.jsonl` and `config.yaml` under `out/vampnet_coarse/` and `out/vampnet_c2f/`, on the
> machine where the training was run.

## 2. Generation

Each run has 80 calls: 10 species/call-type pairs × 8 calls. The AVEX classifiers check whether each
call is recognised as the requested species and call type.

- **`none` mode:** the fine-tuned model gets only the label. The original model gets no information
  about the requested call, so its scores here are a no-label baseline.
- **`vamp` mode:** the model also gets a few pieces of a real training call and builds a new call
  around them. The fine-tuned model gets the label too.

| | Species accuracy | Species macro-F1 | Call-type accuracy | Call-type macro-F1 |
|---|---|---|---|---|
| Original, `none` | 18% | 0.10 | 48% | 0.21 |
| **Fine-tuned, `none`** | **35%** | **0.28** | **58%** | **0.23** |
| Original, `vamp` | 30% | 0.25 | 53% | 0.23 |
| **Fine-tuned, `vamp`** | **35%** | **0.34** | **61%** | **0.28** |
| *Real test calls (reference)* | *77%* | *0.79* | *85%* | *0.58* |

The reference uses up to 8 real test calls for each of the same pairs (62 calls in total).

### Results by pair (`none` mode)

Number of calls recognised correctly:

| Pair | Species: original | Species: fine-tuned | Species: real | Call type: original | Call type: fine-tuned | Call type: real |
|---|---|---|---|---|---|---|
| Atys, Alarm | 0/8 | 4/8 | 5/8 | 6/8 | 8/8 | 8/8 |
| Atys, Watch Call | 0/8 | 5/8 | 3/5 | 0/8 | 0/8 | 1/5 |
| Badius, Alarm | 4/8 | 0/8 | 0/3 | 7/8 | 7/8 | 3/3 |
| Badius, Copulation | 2/8 | 1/8 | 5/8 | 3/8 | 3/8 | 5/8 |
| Campbelli, Alarm | 0/8 | 8/8 | 8/8 | 6/8 | 8/8 | 8/8 |
| Diana, Alarm | 0/8 | 4/8 | 6/8 | 5/8 | 7/8 | 8/8 |
| Diana, Contact | 4/8 | 4/8 | 8/8 | 1/8 | 0/8 | 8/8 |
| Diana, Trill | 4/8 | 0/8 | 1/2 | 0/8 | 0/8 | 0/2 |
| Petaurista, Alarm | 0/8 | 2/8 | 6/6 | 7/8 | 8/8 | 6/6 |
| Polykomus, Alarm | 0/8 | 0/8 | 6/6 | 3/8 | 5/8 | 6/6 |
| **Total** | **14/80** | **28/80** | **48/62** | **38/80** | **46/80** | **53/62** |

## 3. Comparison with F5-TTS

Both models were scored on the same 10 pairs, with 8 calls per pair.

| Fine-tuned model | Species accuracy | Species macro-F1 | Call-type accuracy | Call-type macro-F1 |
|---|---|---|---|---|
| F5-TTS, label only (`none`) | 44% | 0.34 | 58% | 0.21 |
| VampNet, label only (`none`) | 35% | 0.28 | 58% | 0.23 |
| F5-TTS, label + real call (`clip`) | 39% | 0.32 | 61% | 0.30 |
| VampNet, label + real call (`vamp`) | 35% | 0.34 | 61% | 0.28 |

F5-TTS has higher species accuracy, but the gap is too small to name a winner with 80 calls per run.
Full F5-TTS results are in [f5tts_results.md](f5tts_results.md).

## 4. What the results show

- **Species control improved**, mainly in `none` mode, where accuracy doubled. Atys and Campbelli
  improved most. Badius and Diana trill got worse.
- **The fine-tuned model leans towards Campbelli.** AVEX labels 26 of its 80 `none` calls and 32 of
  its 80 `vamp` calls as Campbelli, when only 8 should be. The 8/8 score for Campbelli alarms is
  therefore flattering.
- **Call-type control is still weak.** 60% of the requested calls are alarms, so always answering
  "Alarm" scores 60%. Macro-F1 is therefore more informative than accuracy here.
- **Real-call prompts helped the original model more than the fine-tuned one.** In `vamp` mode,
  species accuracy rose from 18% to 30% for the original and stayed at 35% after fine-tuning.

## 5. Limitations

- **Small sample:** 8 calls per pair and one set of random seeds, so small differences are not
  meaningful.
- **Imperfect classifier:** AVEX also fails on some real calls (e.g. Badius alarms, 0/3 for species).
- **Not yet checked:** how the calls sound to a listener, and whether the model copies training calls.

Basic audio checks found no silent, clipped or duplicate files.

## 6. Possible next steps

1. Tune the guidance strength, which sets how strongly the model follows the label (no retraining).
2. Try starting from WhAM, a version of VampNet already adapted to animal sounds. Its licence does
   not allow sharing the fine-tuned weights.
3. Repeat the evaluation with more calls per pair and several seeds.
4. Compare with TangoFlux and the DiT.
