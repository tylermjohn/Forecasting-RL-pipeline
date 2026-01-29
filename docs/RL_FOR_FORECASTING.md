# Reinforcement Learning for Metaculus Forecasting

## Your Scenario

**Goal:** Train a model to make accurate probability forecasts on Metaculus questions.

**Setup:**
1. Model answers Metaculus question with reasoning + probability
2. Question eventually resolves (YES/NO or continuous outcome)
3. Model gets reward based on accuracy (e.g., Brier score)
4. Model improves its forecasting ability

## The Core RL Concept

**What gets reinforced:** The specific tokens/outputs that led to good predictions

**How it happens:** Through gradient updates that make "good" outputs more likely

## Three Main Approaches to RL for LLMs

### Approach 1: RLHF (Reinforcement Learning from Human Feedback) - Most Common

**Used by:** OpenAI (ChatGPT), Anthropic (Claude), etc.

**How it works:**

```
Step 1: Collect rollouts
-----------------------
Prompt: "Will AI exceed human performance on ImageNet by 2025?"

Model generates:
"Let me think through this step by step:
1. Current ImageNet accuracy is 90%
2. AI progress has been rapid
3. But ImageNet is already saturated
Probability: 75%"

Step 2: Wait for resolution
---------------------------
Question resolves: YES (AI did exceed human performance)
Calculate reward: Brier score = -(1-0.75)² = -0.0625 (good!)

Step 3: Train reward model (one-time setup)
-------------------------------------------
You need pairs of (good forecast, bad forecast) to train a reward model
The reward model learns to predict which forecasts are better

Step 4: PPO (Proximal Policy Optimization)
------------------------------------------
Use the reward model to update the LLM's policy:
- Increase probability of tokens in good forecasts
- Decrease probability of tokens in bad forecasts
- But don't change too much (stay "proximal" to original policy)
```

**Key details:**
- **NOT backpropagating through the environment** (can't backprop through "question resolving")
- **Instead:** Collect trajectories, assign rewards, update policy to favor high-reward trajectories
- **Entire chain of thought gets reinforced** - all tokens that led to the good prediction become more likely

**Code sketch:**
```python
# Step 1: Generate forecasts (rollout phase)
prompts = load_metaculus_questions()
responses = []

for prompt in prompts:
    response = model.generate(prompt)
    # response = "Let me think... [reasoning]... Probability: 75%"
    responses.append({
        'prompt': prompt,
        'response': response,
        'probability': extract_probability(response),
        'question_id': get_question_id(prompt)
    })

# Step 2: Wait for resolutions (could be days/months)
# ... time passes ...

# Step 3: Assign rewards
for response in responses:
    resolution = get_resolution(response['question_id'])
    brier_score = calculate_brier(response['probability'], resolution)
    response['reward'] = -brier_score  # Negative because lower is better

# Step 4: Train with PPO
optimizer = PPOTrainer(model, reward_model)

for batch in batch_responses(responses):
    # Calculate advantages (how much better than expected)
    advantages = compute_advantages(batch)

    # Update policy to make high-reward actions more likely
    for response in batch:
        # Get log probabilities of the tokens model generated
        log_probs = model.get_log_probs(
            prompt=response['prompt'],
            response=response['response']
        )

        # PPO loss: encourage good responses, but don't change too much
        loss = -advantages[response] * log_probs
        loss += kl_divergence(model, reference_model)  # Stay close to original

        loss.backward()
        optimizer.step()
```

### Approach 2: Direct Preference Optimization (DPO) - Simpler Alternative

**Used by:** Many recent models, alternative to RLHF

**How it works:**

```
Step 1: Collect preference pairs
--------------------------------
Good forecast: "Probability: 75%" (Brier: 0.06)
Bad forecast: "Probability: 20%" (Brier: 0.64)

Step 2: Train directly on preferences
-------------------------------------
No separate reward model needed!
Directly train model to prefer good forecast over bad forecast

Loss = -log(σ(score(good) - score(bad)))
```

**Code sketch:**
```python
# After questions resolve, create preference pairs
for question in resolved_questions:
    forecasts = get_forecasts_for_question(question)

    # Rank by Brier score
    forecasts_ranked = sorted(forecasts, key=lambda x: x['brier_score'])

    # Create pairs (better, worse)
    pairs = []
    for i in range(len(forecasts_ranked)):
        for j in range(i+1, len(forecasts_ranked)):
            pairs.append({
                'prompt': question,
                'chosen': forecasts_ranked[i]['response'],  # Better forecast
                'rejected': forecasts_ranked[j]['response']  # Worse forecast
            })

# Train with DPO
for batch in pairs:
    # Get model's score for both responses
    chosen_score = model.get_log_prob(batch['prompt'], batch['chosen'])
    rejected_score = model.get_log_prob(batch['prompt'], batch['rejected'])

    # DPO loss: maximize preference for chosen over rejected
    loss = -F.logsigmoid(chosen_score - rejected_score)

    loss.backward()
    optimizer.step()
```

### Approach 3: Outcome-Based Reward (REINFORCE) - Simplest Conceptually

**How it works:**

```
Step 1: Generate forecast
-------------------------
response = model.generate("Will X happen?")
# "I think it's 60% likely"

Step 2: Get reward when question resolves
-----------------------------------------
Question resolves: YES
reward = -brier_score(0.6, 1.0) = -0.16

Step 3: Reinforce based on outcome
----------------------------------
If reward is GOOD (compared to baseline):
  → Make these tokens MORE likely
If reward is BAD:
  → Make these tokens LESS likely
```

**Code sketch:**
```python
# During rollout
for question in questions:
    response = model.generate(question)
    save_for_later(question, response)

# After resolution
for question, response in resolved_pairs:
    resolution = get_resolution(question)
    reward = -brier_score(extract_prob(response), resolution)

    # REINFORCE algorithm
    log_probs = model.get_log_probs(question, response)
    baseline = average_reward_for_all_questions
    advantage = reward - baseline

    # If this forecast was better than average, reinforce it
    # If worse, discourage it
    loss = -advantage * log_probs

    loss.backward()
    optimizer.step()
```

## What Specifically Gets Reinforced?

**Answer:** The ENTIRE response, including chain of thought.

**Example:**

```
Prompt: "Will fusion energy be commercially viable by 2030?"

Model generates:
"Let me analyze this systematically:

1. Current fusion status:
   - ITER won't be operational until 2025
   - No breakeven achieved yet at scale
   - Engineering challenges remain

2. Timeline considerations:
   - 5 years is very short for commercialization
   - Need: breakeven → pilot plant → commercial deployment
   - Each step takes years

3. Historical precedent:
   - Energy technologies take decades to commercialize
   - Fusion has been "30 years away" for 50 years

My forecast: 8% probability"

Resolution: NO (fusion not commercially viable by 2030)
Brier score: -(0-0.08)² = -0.0064 (excellent!)
```

**What gets reinforced:**
- ✅ The systematic analysis structure
- ✅ Mentioning ITER and breakeven
- ✅ Considering timeline carefully
- ✅ Citing historical precedent
- ✅ The conservative 8% probability
- ✅ **ALL the tokens** that led to this good prediction

**Next time the model sees a similar question:**
- More likely to use systematic analysis
- More likely to mention relevant technical details
- More likely to be conservative on ambitious timelines
- More likely to cite precedent

## Key Insight: Credit Assignment

**The challenge:** Which parts of the reasoning caused the good outcome?

**RL's approach:** Reinforce EVERYTHING in the good trajectory
- This is inefficient but works in practice
- The tokens that actually mattered get reinforced repeatedly
- The irrelevant tokens average out over many examples

**Example:**
```
Good forecast: "Let me think... [100 tokens]... Also the sky is blue... [more reasoning]... 80%"
Resolution: Correct!

The "sky is blue" part gets reinforced even though it's irrelevant.
BUT: Over 1000s of examples, relevant patterns get reinforced consistently,
while irrelevant details don't correlate with rewards.
```

## Does Backpropagation Happen During Generation or Later?

**Answer: LATER (during training phase)**

**Timeline:**

```
Phase 1: Rollout (no gradients, no backprop)
--------------------------------------------
for question in metaculus_questions:
    with torch.no_grad():  # No gradients!
        response = model.generate(question)
        save_to_buffer(question, response)

# Wait days/weeks/months for resolutions
# ... time passes ...

Phase 2: Training (backpropagation happens here)
------------------------------------------------
for batch in replay_buffer:
    # Add rewards from resolutions
    add_rewards(batch)

    # NOW we backpropagate
    loss = compute_rl_loss(batch)
    loss.backward()  # <-- Backprop happens here
    optimizer.step()
```

**Key point:** You don't backpropagate through the environment (question resolving). You:
1. Collect (prompt, response, reward) tuples
2. Store them in a replay buffer
3. Later, sample from buffer and do supervised learning to make high-reward responses more likely

## Practical Implementation for Metaculus

### Option 1: Wait for Real Resolutions (Slow but Realistic)

```python
# Week 1: Generate forecasts
model.generate_forecasts(metaculus_questions)
# Save all forecasts to database

# Week 4: First questions resolve
resolved = get_resolved_questions()
# Train on these resolutions

# Week 8: More questions resolve
resolved = get_resolved_questions()
# Continue training

# Advantage: Real-world accuracy
# Disadvantage: Very slow feedback (weeks/months)
```

### Option 2: Use Historical Data (Fast Bootstrapping)

```python
# Get 10,000 historical Metaculus questions with resolutions
historical_questions = load_historical_metaculus_data()

# Generate forecasts for historical questions
for question in historical_questions:
    forecast = model.generate(question['prompt'])
    reward = -brier_score(forecast, question['resolution'])
    training_data.append({
        'prompt': question['prompt'],
        'response': forecast,
        'reward': reward
    })

# Train with RL on this historical data
train_with_ppo(model, training_data)

# Then deploy on new questions
```

### Option 3: Hybrid (Best of Both)

```python
# Phase 1: Pretrain on historical data
train_on_historical_metaculus()

# Phase 2: Deploy and collect real forecasts
deploy_to_real_metaculus()

# Phase 3: Periodically retrain as questions resolve
while True:
    sleep(weeks=1)
    new_resolutions = get_new_resolutions()
    if len(new_resolutions) > 100:
        finetune_with_ppo(new_resolutions)
```

## What About Just Fine-Tuning? (Not RL)

**Alternative approach:** Skip RL, just do supervised fine-tuning

```python
# Collect examples of GOOD forecasts (from expert humans or past data)
good_forecasts = [
    {
        'prompt': "Will X happen?",
        'response': "Analysis: [reasoning]... Probability: 75%",
        'resolution': YES,
        'brier_score': 0.06  # Good!
    },
    # ... more examples ...
]

# Fine-tune like any other supervised task
for example in good_forecasts:
    loss = -model.get_log_prob(example['prompt'], example['response'])
    loss.backward()
    optimizer.step()
```

**Difference from RL:**
- Supervised: Learn from pre-selected good examples
- RL: Model generates its OWN forecasts, gets rewarded for good ones

**Advantage of RL:**
- Model explores different reasoning strategies
- Can discover novel approaches that aren't in the training set
- More robust to distribution shift

**Advantage of supervised:**
- Much simpler to implement
- More stable training
- Faster (no need to wait for rollouts)

## Concrete Example: Full RL Loop

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import PPOTrainer, PPOConfig

# Load model
model = AutoModelForCausalLM.from_pretrained("your-gpt2-model")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# RL config
ppo_config = PPOConfig(
    learning_rate=1e-5,
    batch_size=16,
    mini_batch_size=4,
)

ppo_trainer = PPOTrainer(
    config=ppo_config,
    model=model,
    tokenizer=tokenizer,
)

# Step 1: Generate forecasts (no gradients)
questions = load_metaculus_questions()
rollouts = []

for question in questions:
    with torch.no_grad():
        response = model.generate(
            tokenizer.encode(question, return_tensors="pt"),
            max_length=512
        )
        response_text = tokenizer.decode(response[0])

        rollouts.append({
            'query': question,
            'response': response_text,
            'tokens': response,
            'question_id': question.id
        })

# Step 2: Wait for resolutions (this could take weeks!)
# ... time passes ...

# Step 3: Calculate rewards
for rollout in rollouts:
    resolution = get_resolution(rollout['question_id'])
    probability = extract_probability(rollout['response'])
    brier = calculate_brier_score(probability, resolution)
    rollout['reward'] = torch.tensor(-brier)  # Negative because lower is better

# Step 4: PPO training
for batch in batch_rollouts(rollouts):
    query_tensors = [r['tokens'] for r in batch]
    response_tensors = [r['tokens'] for r in batch]
    rewards = [r['reward'] for r in batch]

    # PPO step (handles all the complex RL math internally)
    stats = ppo_trainer.step(
        query_tensors,
        response_tensors,
        rewards
    )

    print(f"Mean reward: {stats['ppo/mean_reward']}")
    print(f"Loss: {stats['ppo/loss/total']}")
```

## Summary: What Gets Reinforced and How

**What gets reinforced:**
- ✅ ALL tokens in the response (including chain of thought)
- ✅ The reasoning steps that led to the forecast
- ✅ The final probability number
- ✅ Everything from prompt to completion

**How it happens:**
1. **NOT** during generation (no backprop through environment)
2. **LATER** during training phase:
   - Calculate how good the forecast was (reward)
   - Use gradient descent to make good forecasts more likely
   - Use algorithms like PPO or DPO to update the policy

**When backprop happens:**
- After collecting rollouts
- During periodic training updates
- Using saved (prompt, response, reward) tuples

**The magic:** Over many examples, the model learns patterns like:
- "Conservative probabilities on ambitious tech timelines usually score well"
- "Checking base rates improves accuracy"
- "Detailed analysis leads to better calibration"

These patterns get encoded in the weights through standard backpropagation, just like supervised learning, but guided by RL rewards instead of labels.

## Recommended Approach for Metaculus

**Phase 1: Start Simple (Supervised)**
- Collect historical Metaculus forecasts + resolutions
- Fine-tune on good forecasts (Brier < 0.1)
- This gives you a baseline forecasting model

**Phase 2: Add RL (Advanced)**
- Deploy model to generate forecasts
- As questions resolve, collect rewards
- Periodically retrain with PPO/DPO
- Model improves over time through real feedback

**Phase 3: Iterate**
- Monitor calibration curves
- Adjust reward function (maybe weight recent questions more)
- Continue collecting data and retraining
