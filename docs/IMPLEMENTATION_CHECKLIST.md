# Implementation Checklist - RL Forecasting Pipeline

**Status:** Design complete, ready for implementation after applying Gemini fixes
**Last Updated:** Jan 19, 2026

## Critical Fixes Required (Before Implementation)

### 1. Use TRL's PPOTrainer (Don't Write Manual Loop)

**Why:** Manual PPO implementation was incorrect (missing value training, wrong loss calculation)

**Action:**
```python
# Replace manual _ppo_update with:
from trl import PPOTrainer, PPOConfig

self.ppo_trainer = PPOTrainer(
    model=model.model,
    config=PPOConfig(...),
    tokenizer=model.tokenizer
)

# Then call:
stats = self.ppo_trainer.step(queries, responses, rewards)
```

**Files to modify:**
- `forecast_rl/training/ppo_trainer.py` - Replace manual loop with TRL

---

### 2. Use PEFT/LoRA (Not Full Fine-Tuning)

**Why:** Full fine-tuning requires 2x memory (28GB for 7B model). LoRA only needs ~14GB.

**Action:**
```python
from peft import LoraConfig, get_peft_model

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, peft_config)
```

**Files to modify:**
- `forecast_rl/models/policy.py` - Add LoRA configuration
- `forecast_rl/training/config.py` - Add PEFT config options

---

## Important Additions

### 3. Add Supervised Fine-Tuning (SFT) Script

**Why:** Need warm-start before RL training

**Action:** Create `forecast_rl/training/supervised_warmstart.py`

**Implementation:**
- Load historical questions (Brier < 0.15)
- Train model to generate reasoning + correct answer
- Standard language model loss
- Run BEFORE PPO training

---

### 4. Implement API Pagination

**Why:** Hardcoded `limit=100` prevents reaching 1000+ questions goal

**Action:** Update all platform clients with pagination loop

**Files to modify:**
- `forecast_rl/data/metaculus.py`
- `forecast_rl/data/polymarket.py`
- `forecast_rl/data/manifold.py`
- `forecast_rl/data/kalshi.py`
- `forecast_rl/data/predictit.py`

---

### 5. Fix Brittle String Slicing

**Why:** String-level slicing can fail with certain tokenizers

**Action:** Slice at token level before decoding

```python
# In _generate_reasoning:
input_length = len(inputs['input_ids'][0])
generated_tokens = outputs[0][input_length:]
reasoning = self.tokenizer.decode(generated_tokens)
```

**Files to modify:**
- `forecast_rl/models/policy.py` - Fix `_generate_reasoning`

---

### 6. Add Tokenizer-Specific Yes/No Lookup

**Why:** Hardcoded `" Yes"` may not work with all tokenizers

**Action:** Find Yes/No tokens at initialization

```python
def __init__(self, ...):
    self.yes_token_id = self._find_yes_token()
    self.no_token_id = self._find_no_token()
```

**Files to modify:**
- `forecast_rl/models/policy.py` - Add token lookup methods

---

## Implementation Order

### Phase 1: Core Fixes (Critical)
1. ✅ Integrate `trl.PPOTrainer` (replace manual loop)
2. ✅ Add PEFT/LoRA configuration
3. ✅ Fix token-level slicing
4. ✅ Add Yes/No token lookup

### Phase 2: Data Layer
5. ✅ Implement pagination in all platform clients
6. ✅ Add multi-platform aggregator
7. ✅ Add predictions database

### Phase 3: Training
8. ✅ Implement SFT warm-start script
9. ✅ Integrate TRL PPO trainer
10. ✅ Add evaluation metrics

### Phase 4: Production Deployment
11. ✅ Create production deployment script
12. ✅ Add continuous monitoring loop
13. ✅ Test end-to-end on historical data

### Phase 5: Documentation & Demo
14. ✅ Write comprehensive README
15. ✅ Create Llama demo script
16. ✅ Document limitations and contamination

---

## Testing Checklist

### Unit Tests
- [ ] All platform clients fetch and parse questions correctly
- [ ] Deduplication logic works across platforms
- [ ] Brier score calculation is correct
- [ ] Token-level slicing works with multiple tokenizers
- [ ] Yes/No token lookup succeeds for common tokenizers
- [ ] Predictions database CRUD operations work

### Integration Tests
- [ ] Multi-platform aggregator reaches 1000+ questions
- [ ] End-to-end: Generate forecast → store → resolve → update weights
- [ ] TRL PPOTrainer integrates correctly
- [ ] PEFT/LoRA reduces memory as expected
- [ ] SFT warm-start improves baseline performance

### Production Tests
- [ ] Continuous monitoring loop runs without crashes
- [ ] API pagination fetches all available questions
- [ ] Resolutions are detected and processed correctly
- [ ] Model weights update when batch size threshold reached
- [ ] Database handles concurrent reads/writes

---

## Memory Requirements (After LoRA Fix)

**Before (Full Fine-Tuning):**
- Base model: ~14GB
- Reference model: ~14GB
- Total: ~28GB (requires A100/H100)

**After (LoRA):**
- Base model: ~14GB
- LoRA adapters: ~0.2GB
- Total: ~14.2GB (fits on 3090/4090)

---

## Dependencies (Final)

```toml
[project]
dependencies = [
    "torch==2.1.0",
    "transformers==4.35.0",
    "trl==0.7.4",  # CRITICAL: PPOTrainer
    "peft==0.6.0",  # CRITICAL: LoRA
    "datasets==2.14.5",
    "accelerate==0.24.1",
    "requests==2.31.0",
    "pandas==2.1.3",
    "numpy==1.24.3",
    "matplotlib==3.8.0",
    "seaborn==0.13.0",
    "scikit-learn==1.3.2",
]
```

---

## Success Criteria

- ✅ Package installs with `pip install -e .`
- ✅ Can fetch 1000+ questions from multi-platform aggregator
- ✅ SFT warm-start improves baseline Brier score
- ✅ PPO training runs without errors
- ✅ Memory usage < 16GB with LoRA
- ✅ Production deployment script runs continuously
- ✅ Resolutions trigger weight updates correctly
- ✅ All tests pass
- ✅ Documentation is complete

---

## Timeline (Updated)

**Total:** 10 days for production-ready package

1. **Days 1-2:** Core fixes (TRL, LoRA, string slicing, token lookup)
2. **Days 2-4:** Multi-platform data layer (with pagination)
3. **Days 4-5:** SFT warm-start implementation
4. **Days 5-7:** PPO training with TRL integration
5. **Days 7-8:** Production deployment script
6. **Days 8-9:** Testing and validation
7. **Day 10:** Documentation and demo

---

## Next Steps

1. ✅ Review Gemini feedback (DONE)
2. ✅ Create implementation checklist (DONE)
3. ⏳ **Apply critical fixes to PLAN.md**
4. ⏳ Begin implementation (Phase 1: Core fixes)
5. ⏳ Run tests after each phase
6. ⏳ Deploy for production forecasting

---

**Status:** Ready to begin implementation after applying Gemini fixes
