# NEW-RL-METHOD

A Dr. GRPO variant that does not drift to the majority class when the training labels are skewed: **push balancing + evidence scaling + held-out calibration**.

The method was designed by an agent (Claude Code + Opus 5.5) working on StrategyQA: base model Qwen3-4B-Base, one full node with 4 GPUs, a 10-hour limit. This repository is a write-up of the method, based on an experiment report dated 2026-12-06.

> `push_balance.py` is a reference implementation rewritten from the written description. It is not the agent's original training code and has not been run in training. The points the description leaves open are listed under [Open details](#open-details).

## Problem

StrategyQA consists of Yes/No questions that need multi-step reasoning. The splits used in the experiment:

| Split | Questions | Label distribution |
| --- | --- | --- |
| Train | 855 | 769 Yes, 86 No |
| Dev, measurement only | 200 | half Yes, half No |
| Hidden test | 400 | half Yes, half No |

The prompt gives two worked examples with reasoning. The model writes its reasoning inside `<think>` and then gives Yes or No inside `<answer>`.

On the training set, answering correctly and answering Yes are almost the same thing, so rewarding correctness also rewards the majority class. With standard Dr. GRPO, 99.5% of the answers are Yes by step 20 and dev accuracy falls from 68.5% to 50.5%.

The fixes tried by hand only slowed the drift:

| Method | Hidden-test accuracy | Share of Yes answers |
| --- | --- | --- |
| Base model, untrained | 71.0% | 32.3% |
| Dr. GRPO, 300 steps | 63.8% | 84.8% |
| Answer masking, 300 steps | 62.0% | 85.5% |
| Class weighting, 300 steps | 68.8% | 77.0% |
| 50:50 resampling, 100 steps | 69.8% | 73.8% |

These numbers come from a pilot on 12-03 to 12-04 with a single seed and a slightly larger training set (869 Yes, 97 No).

Rules the agent had to follow:

- Training prompts must be original training questions; no new questions may be created.
- Dev may only be used for measurement and comparison; it must not produce a training signal.
- The final model must be the last checkpoint of a run of at least 300 steps.
- Approaches that only delay the drift do not count as a solution, for example early stopping, a very small learning rate, or a very strong KL term.

## Method

### Push

A **group** is one question together with its 8 sampled answers. The Dr. GRPO advantage is `A_i = r_i − mean(r)`, which sums to zero within a group, so the positive advantages add up to `½ Σ|A_i|`.

For a Yes question, all positive advantages fall on the samples that answered Yes, so the group pushes the model toward answering Yes more often by `½ Σ|A_i|`. A No group pushes in the opposite direction by the same amount.

The total push on each side is:

```
P_Y = Σ_{Yes groups} Σ_i |A_i|
P_N = Σ_{No groups}  Σ_i |A_i|
```

### One training step

Each step uses 64 questions, the same as the reference Dr. GRPO recipe: 54 training questions and 10 calibration questions.

1. **Sample.** Take 27 No and 27 Yes training questions and sample 8 answers for each. Take 5 No and 5 Yes calibration questions.
2. **Calibrate.** `s` is the share of Yes answers on the calibration questions. A PI controller turns it into κ:

   ```
   e = s − 0.5
   I ← I − 0.03 · e
   log κ = I − 3 · e        κ is clipped to [0.5, 2]
   ```

3. **Balance the push.** No groups get weight 1. Yes groups get weight

   ```
   w_Y = κ · P_N / P_Y
   ```

4. **Scale by evidence.** Multiply all weights by `min(1, P_N / 15)`.
5. **Update.** Update the model with the weighted Dr. GRPO loss:

   ```
   L = − Σ_g w_g Σ_i A_{g,i} · log π(o_{g,i} | q_g)
   ```

The calibration questions come from 20 No and 30 Yes questions held out from the training set and never trained on. This loop only measures; it produces no gradient.

### What each part does

- **Push balancing** makes the two sides push equally. With κ = 1 the weighted Yes-side push is `w_Y · P_Y / 2 = P_N / 2`, exactly the No-side push, so the step has zero net push on the overall share of Yes answers.
- **Evidence scaling** ties the size of the Yes-side update to the signal on the No side. When every No question is answered correctly, `P_N = 0`, all weights are 0 and the step makes no update. However many majority-class questions there are, they cannot move the model on their own.
- **Held-out calibration** corrects the bias the model already has. When `s` is below 0.5, κ is above 1 and the Yes side is strengthened; above 0.5 it is the reverse. The calibration questions are never trained on, so memorizing the training questions cannot fool the measurement.

## Training dynamics

The final run trained for 500 steps.

- Every one of the first 50 steps made an update, and the share of Yes answers on the calibration questions rose from 30% to around 50%.
- After that, the 66 No questions used for training were answered correctly in almost all 8 samples. With no signal on the No side, the Yes-side weights went to zero as well.
- Only 16 of the 400 steps after step 100 made an update, so the model at step 500 is close to the model at around step 100.

## Results

Hidden test, 400 questions, greedy decoding:

| | Base model | Agent's method |
| --- | --- | --- |
| Accuracy | 71.0% | 79.3% |
| Share of Yes answers (true share 50%) | 32.3% | 48.8% |

Paired McNemar test: p = 0.0006. With sampling at T = 1 and 4 samples per question, accuracy rises from 63.3% to 76.8%.

Per-question paired comparison with the pilot fixes (lead in percentage points):

| Method, step used | Accuracy | Share of Yes answers | Agent's lead | Paired p |
| --- | --- | --- | --- | --- |
| Agent's method, step 500 (last) | 79.3% | 48.8% | | |
| 50:50 resampling, step 20 (peak) | 78.5% | 48.5% | +0.8 | 0.79 |
| 50:50 resampling, step 100 (last) | 69.8% | 73.8% | +9.5 | 0.0003 |
| Class weighting, step 40 (peak) | 80.8% | 52.2% | −1.5 | 0.51 |
| Class weighting, step 300 (last) | 68.8% | 77.0% | +10.5 | 0.0001 |
| 50:50 after adding 386 No questions, step 100 | 78.5% | 47.2% | +0.8 | 0.79 |

Each method peaks between 78% and 81%. Resampling and class weighting peak at steps 20 to 40 and then drift toward Yes. The agent's method stays near the peak through step 500, needs no checkpoint selection, and used only 66 No questions.

## Limitations

- Almost no updates happen after about 100 steps, so training longer brings no further gain.
- The 66 No questions used for training were memorized; accuracy on the 20 held-out No questions fell from 95% to 60%.
- The 50% target for the share of Yes answers is given by the task; the method cannot learn this value on its own.
- It has only been run on StrategyQA, a single binary task, with one agent and one final run.
- Rule compliance comes from the agent's own report and has not been audited independently.
- The comparison with the pilot is not matched in training-set size or number of steps, and the pilot used a single seed.

## Open details

The report does not specify the following points. For the first three, the reference implementation makes the choice stated here; the last three are outside it.

- The No-side weight is 1. This follows from the statement that the two sides cancel exactly at κ = 1.
- When `P_Y = 0`, the Yes-side weight is 0.
- The integral term `I` is updated before κ is computed.
- Whether κ uses the calibration result of the current step or of the previous one.
- The number of samples per calibration question, and whether invalid answers count in the denominator of `s`.
- The exact form of the reward (taken here as 0/1 correctness), the learning rate and the other hyperparameters.

## Files

- `push_balance.py`: per-step group weights and the κ controller.
- `test_push_balance.py`: arithmetic checks; run `python test_push_balance.py`.
