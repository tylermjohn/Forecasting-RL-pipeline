# RL vs Supervised Fine-Tuning on (Prompt, Response, Reward) Tuples

## The Question

What's the difference between:
1. **RL (PPO, DPO, etc.)** on (prompt, response, reward) tuples
2. **Supervised fine-tuning** on the same tuples (just treating high-reward responses as "correct")

## TL;DR

**The key difference:** How rewards are used to update the model.

- **Supervised FT:** Binary (include or exclude examples)
- **RL:** Continuous gradient weighting based on reward magnitude

But it's more nuanced than that...

---

## Approach 1: Supervised Fine-Tuning with Filtering

**Method:** Only fine-tune on high-reward responses

```python
# Filter for good forecasts
good_forecasts = [
    (prompt, response)
    for prompt, response, reward in data
    if reward > threshold  # e.g., Brier < 0.1
]

# Standard supervised learning
for prompt, response in good_forecasts:
    loss = -model.get_log_prob(prompt, response)
    loss.backward()
    optimizer.step()
```

**What this does:**
- Makes good responses more likely
- Ignores bad responses (doesn't make them less likely)
- Treats all "good" responses equally (reward=0.9 same as reward=0.5)

**Problem:**
- ❌ Wastes information from bad responses
- ❌ Doesn't distinguish between "pretty good" and "excellent"
- ❌ No explicit mechanism to make bad responses less likely

---

## Approach 2: Weighted Supervised Fine-Tuning

**Method:** Weight the loss by reward magnitude

```python
for prompt, response, reward in data:
    loss = -reward * model.get_log_prob(prompt, response)
    loss.backward()
    optimizer.step()
```

**What this does:**
- High reward → strong push to make response more likely
- Low reward → weak push (or negative push if reward < 0)
- Uses full spectrum of reward information

**This is getting closer to RL!** But still missing something...

---

## Approach 3: True RL (PPO)

**Method:** Maximize expected reward while staying close to reference policy

```python
for prompt, response, reward in data:
    # Get log prob under current policy
    log_prob_current = model.get_log_prob(prompt, response)

    # Get log prob under old/reference policy
    log_prob_old = reference_model.get_log_prob(prompt, response)

    # Calculate advantage (how much better than expected)
    advantage = reward - baseline

    # PPO objective
    ratio = torch.exp(log_prob_current - log_prob_old)
    clipped_ratio = torch.clamp(ratio, 1-epsilon, 1+epsilon)
    loss = -torch.min(ratio * advantage, clipped_ratio * advantage)

    # Add KL penalty (don't drift too far from reference)
    kl_penalty = kl_divergence(model, reference_model)
    loss += beta * kl_penalty

    loss.backward()
    optimizer.step()
```

**What this does differently:**
- ✅ Uses advantages (reward - baseline) instead of raw rewards
- ✅ Clips updates to prevent too-large changes
- ✅ Explicitly penalizes divergence from reference policy
- ✅ More stable training

---

## Key Differences Explained

### Difference 1: Advantages vs Raw Rewards

**Supervised weighted FT:**
```python
loss = -reward * log_prob
# If reward = 0.8, push this response to be more likely
# If reward = 0.3, push this response to be more likely (but less strongly)
```

**RL with advantages:**
```python
baseline = average_reward_across_all_responses
advantage = reward - baseline
loss = -advantage * log_prob

# If reward = 0.8 and baseline = 0.5:
#   advantage = 0.3 → push this response to be MORE likely
# If reward = 0.3 and baseline = 0.5:
#   advantage = -0.2 → push this response to be LESS likely
```

**Why this matters:**

Example: You have two forecasts:
- Forecast A: reward = 0.7
- Forecast B: reward = 0.3
- Average baseline: 0.5

**Supervised weighted FT:**
- Makes A more likely (weight 0.7)
- Makes B more likely (weight 0.3)
- Both improve, just different amounts

**RL with advantages:**
- Makes A more likely (advantage = +0.2)
- Makes B LESS likely (advantage = -0.2)
- Actively discourages below-average responses

### Difference 2: Policy Constraint (KL Divergence)

**Supervised FT:**
```python
# No constraint on how much the model can change
# Could catastrophically overfit to recent examples
```

**RL (PPO):**
```python
# Explicit constraint: don't drift too far from reference policy
kl_penalty = KL(current_model || reference_model)
loss += beta * kl_penalty

# Prevents:
# - Catastrophic forgetting
# - Mode collapse
# - Overfitting to recent high-reward examples
```

**Real-world impact:**

Imagine you fine-tune on 100 Metaculus questions and the model discovers:
"Always predict 50% for everything" gets decent average Brier score.

**Supervised FT:** Might collapse to this strategy
**RL with KL penalty:** Prevented from abandoning its diverse reasoning

### Difference 3: Clipping (PPO-specific)

**Supervised weighted FT:**
```python
# No limit on gradient magnitude
# One extremely high-reward example could dominate
```

**PPO:**
```python
# Clip the ratio of new/old probabilities
ratio = exp(log_prob_new - log_prob_old)
clipped_ratio = clamp(ratio, 1-epsilon, 1+epsilon)

# Prevents any single update from changing the policy too much
# Even if reward is extremely high
```

**Example:**

You get a forecast with reward = 10.0 (extremely good, rare event)

**Supervised weighted FT:**
- Makes this response 10x more likely
- Could overfit to this single example

**PPO with clipping:**
- Makes it more likely, but limited by epsilon (e.g., 1.2x max)
- Prevents overfitting to outliers

---

## Concrete Example

Let's say you have these Metaculus forecasts:

```
Question: "Will AI beat humans at Go by 2020?"

Forecast A: "Definitely not, too complex. 5%"
- Resolution: YES (happened in 2016)
- Brier score: 0.90 (terrible!)
- Reward: -0.90

Forecast B: "Possible but unlikely. 30%"
- Resolution: YES
- Brier score: 0.49 (mediocre)
- Reward: -0.49

Forecast C: "Recent progress suggests yes. 70%"
- Resolution: YES
- Brier score: 0.09 (excellent!)
- Reward: -0.09

Average reward: -0.49 (baseline)
```

### What Each Method Does

**Method 1: Supervised FT with filtering (threshold = -0.3)**
```python
# Only train on Forecast C (passes threshold)
loss_C = -log_prob("Recent progress suggests yes. 70%")
# Result: Makes C more likely
# A and B: Unchanged (ignored)
```

**Method 2: Weighted supervised FT**
```python
loss_A = -(-0.90) * log_prob("Definitely not, too complex. 5%")
loss_B = -(-0.49) * log_prob("Possible but unlikely. 30%")
loss_C = -(-0.09) * log_prob("Recent progress suggests yes. 70%")

# Note: All are negative rewards, so signs flip
# Result:
# - Makes A much LESS likely (weight 0.90)
# - Makes B moderately LESS likely (weight 0.49)
# - Makes C slightly LESS likely (weight 0.09)
# Wait, this is wrong! We want C to be MORE likely!
```

**Fix for weighted supervised:**
```python
# Need to use advantage, not raw reward
loss_A = -(-0.90 - (-0.49)) * log_prob(A) = -(-0.41) * log_prob(A)
loss_B = -(-0.49 - (-0.49)) * log_prob(B) = 0
loss_C = -(-0.09 - (-0.49)) * log_prob(C) = -(0.40) * log_prob(C)

# Result:
# - Makes A LESS likely (advantage = -0.41)
# - Leaves B unchanged (advantage = 0)
# - Makes C MORE likely (advantage = 0.40)
```

**Method 3: True RL (PPO)**
```python
baseline = -0.49

advantage_A = -0.90 - (-0.49) = -0.41
advantage_B = -0.49 - (-0.49) = 0
advantage_C = -0.09 - (-0.49) = 0.40

# PPO adds:
# 1. Clipping (prevent too-large updates)
# 2. KL penalty (stay close to reference policy)
# 3. Multiple epochs over the same data

# Result:
# - Makes A LESS likely (but clipped to max decrease)
# - Leaves B unchanged
# - Makes C MORE likely (but clipped to max increase)
# - Maintains overall policy coherence via KL penalty
```

---

## So... Is Weighted Supervised FT with Advantages Just RL?

**Almost, but not quite!**

```python
# This weighted supervised approach:
for prompt, response, reward in data:
    advantage = reward - baseline
    loss = -advantage * model.get_log_prob(prompt, response)
    loss.backward()
    optimizer.step()

# Is very similar to basic REINFORCE algorithm!
# But missing:
# - Clipping (PPO)
# - KL penalty (prevents drift)
# - Importance sampling (off-policy corrections)
# - Value function learning (better baselines)
```

**In practice:** Weighted supervised with advantages can work reasonably well for simple cases, but RL algorithms add important stability mechanisms.

---

## When Does It Matter?

### Supervised FT (filtering) is fine when:
- ✅ You have lots of high-quality examples
- ✅ You don't care about learning from failures
- ✅ Simple binary "good vs bad"

### Weighted supervised FT (with advantages) is fine when:
- ✅ You want to learn from full reward spectrum
- ✅ Dataset is small (can't afford to filter)
- ✅ Rewards are well-calibrated

### True RL (PPO/DPO) is important when:
- ✅ Long-term credit assignment (multi-step problems)
- ✅ Need policy stability (prevent mode collapse)
- ✅ Exploring vs exploiting (model generates own data)
- ✅ Off-policy learning (reuse old data efficiently)

---

## For Metaculus Specifically

**Forecasting is actually a SIMPLE reward setup:**
- Single-step (one forecast → one reward)
- Immediate reward (no delayed consequences)
- Well-defined reward (Brier score)

**Therefore:** Weighted supervised FT with advantages might be sufficient!

```python
# Simple approach for Metaculus
for question, forecast, resolution in data:
    brier = calculate_brier(forecast, resolution)
    reward = -brier
    baseline = average_brier_across_all_forecasts
    advantage = reward - baseline

    loss = -advantage * model.get_log_prob(question, forecast)
    loss.backward()
    optimizer.step()
```

**When to upgrade to PPO:**
- If you want the model to generate forecasts (not just evaluate pre-generated ones)
- If you're doing multi-step reasoning (e.g., research → forecast → update)
- If training becomes unstable

---

## The Real Difference: Where the Data Comes From

**Biggest practical difference between RL and supervised:**

**Supervised FT:**
```python
# Data comes from humans, other models, or historical examples
data = load_expert_forecasts()  # Pre-existing
for prompt, response in data:
    train(prompt, response)
```

**RL:**
```python
# Data comes from the MODEL ITSELF exploring
for prompt in environment:
    response = model.generate(prompt)  # Model's own outputs
    reward = environment.evaluate(response)
    train(prompt, response, reward)
```

**This enables:**
- ✅ Model discovers its own strategies
- ✅ Can explore beyond training distribution
- ✅ Continuous improvement through self-play

---

## Recommendation for Your Project

**Start simple, add complexity as needed:**

**Phase 1: Supervised FT**
```python
# Filter for good historical forecasts
good_forecasts = filter(historical_data, brier_score < 0.15)
finetune(model, good_forecasts)
```

**Phase 2: Weighted supervised with advantages**
```python
# Use all data, weight by advantage
for forecast in historical_data:
    advantage = forecast.reward - baseline
    weighted_train(model, forecast, advantage)
```

**Phase 3: True RL (if needed)**
```python
# Only if you want model to explore novel strategies
ppo_trainer.train(model, environment)
```

**For Metaculus, Phase 2 is probably sufficient!** The main value of full RL would be if you want the model to discover completely novel forecasting strategies through exploration.

---

## Summary

| Approach | Updates on bad examples? | Uses reward magnitude? | Prevents drift? | Complexity |
|----------|-------------------------|----------------------|----------------|------------|
| Supervised (filtered) | No | No | No | Low |
| Weighted supervised | Yes (if using advantages) | Yes | No | Medium |
| RL (PPO/DPO) | Yes | Yes | Yes | High |

**The core innovation of RL:** Not just that it uses rewards, but that it:
1. Actively makes below-average responses less likely
2. Prevents catastrophic drift from reference policy
3. Enables exploration (model generates its own training data)

**For static datasets where model doesn't generate its own data:** Weighted supervised with advantages gets you 80% of the way there with 20% of the complexity.
