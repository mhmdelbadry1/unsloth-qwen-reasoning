# GRPO Training - Complete Explanation

## 🎯 What is GRPO?

**GRPO (Generative Reward Policy Optimization)** is a Reinforcement Learning method that teaches AI models to generate **correct answers** by rewarding good outputs and penalizing bad ones.

Think of it like training a dog:
- **SFT (Supervised Fine-Tuning)** = Teaching the dog tricks by showing examples
- **GRPO** = Rewarding the dog with treats when it does the trick correctly

## 🔬 How GRPO Works

### 1. **Generation Phase**
The model generates **multiple answers** (4 in our case) for each question:
```
Question: "What is 2+2?"
Model generates:
- Answer 1: <reasoning>2+2=4</reasoning><answer>4</answer> ✅
- Answer 2: <reasoning>2+2=5</reasoning><answer>5</answer> ❌
- Answer 3: <reasoning>Add them</reasoning><answer>4</answer> ✅
- Answer 4: <reasoning>It's 3</reasoning><answer>3</answer> ❌
```

### 2. **Reward Calculation**
Each answer gets a score based on our **reward functions**:

#### **Reward Function 1: Format Reward**
- Checks if answer uses proper XML tags: `<reasoning>...</reasoning><answer>...</answer>`
- **Reward:** 1.0 for correct format, 0.0 otherwise

#### **Reward Function 2: Correctness Reward**
- Compares model's answer against **ground truth** from GSM8K dataset
- **Reward:** 2.0 if correct, 0.0 if wrong

#### **Reward Function 3: Soft Format Reward**
- Small reward (0.1) for having tags at all, even if malformed
- Encourages the model to use structure

**Example Scoring:**
```
Answer 1: Format=1.0 + Correct=2.0 + Soft=0.0 = 3.0 total ✅ BEST
Answer 2: Format=1.0 + Correct=0.0 + Soft=0.0 = 1.0 total
Answer 3: Format=1.0 + Correct=2.0 + Soft=0.0 = 3.0 total ✅ BEST
Answer 4: Format=1.0 + Correct=0.0 + Soft=0.0 = 1.0 total
```

### 3. **Policy Update**
The model learns to **increase probability** of high-reward answers and **decrease probability** of low-reward answers.

```python
# Simplified concept:
if answer_got_high_reward:
    model.learn("Do this more often")
else:
    model.learn("Avoid this")
```

## 📊 What We Did in Our GRPO Training

### **Dataset: GSM8K (Math Problems)**
We chose **math problems** because:
- ✅ **Verifiable answers** (we can check if "42" is correct)
- ✅ **Requires reasoning** (not just memorization)
- ✅ **Clear ground truth** (answer is in dataset)

Example:
```json
{
  "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
  "answer": "9"  // Ground truth
}
```

### **Training Configuration**
```python
MAX_STEPS = 20           # Ultra-fast demo run
NUM_GENERATIONS = 4      # Generate 4 answers per question
BATCH_SIZE = 4           # Process 4 questions at once
LEARNING_RATE = 5e-6     # Lower than SFT (RL is sensitive)
```

### **Why Math → Better General Reasoning?**
Training on **verifiable math** builds a "logic muscle":
- Model learns to **break down problems** step-by-step
- Model learns to **verify its own reasoning**
- This skill **transfers** to creative/coding tasks

It's like learning chess improves general problem-solving, even though chess is specific.

## 🔄 GRPO vs SFT Comparison

| Aspect | SFT (Supervised) | GRPO (Reinforcement) |
|--------|------------------|----------------------|
| **Goal** | Mimic examples | Maximize reward |
| **Feedback** | "Copy this answer" | "This answer scored 3.0/3.0" |
| **Strength** | Learns format & style | Learns correctness |
| **Weakness** | May copy wrong patterns | Slow to train |
| **Use Case** | Initial training | Fine-tuning for accuracy |

## 📈 Expected Improvements from GRPO

**Before GRPO (SFT Only):**
- Test 2 (Dice): "1+7=8 on a 6-sided die" ❌ (Hallucination)
- Test 4 (Science): Empty reasoning ❌

**After GRPO (Expected):**
- ✅ Fewer hallucinations (penalized by correctness reward)
- ✅ More consistent XML formatting (rewarded)
- ✅ Better step-by-step reasoning (learns from high-reward answers)

## 🛠️ Technical Implementation

### **Reward Function Code**
```python
def correctness_reward_func(prompts, completions, answer, **kwargs):
    """Reward for getting the correct answer"""
    rewards = []
    for completion, true_answer in zip(completions, answer):
        content = extract_content(completion)
        
        # Extract answer from <answer>...</answer> tags
        if "<answer>" in content and "</answer>" in content:
            start = content.find("<answer>") + 8
            end = content.find("</answer>")
            response_answer = content[start:end].strip()
        
        # Check if ground truth matches
        if true_answer in response_answer:
            rewards.append(2.0)  # Big reward!
        else:
            rewards.append(0.0)
    return rewards
```

### **Key Innovation: Multi-Generation**
Instead of generating 1 answer, GRPO generates **4 answers** and compares them:
```
Question → [Answer A, Answer B, Answer C, Answer D]
           ↓
       [Score A, Score B, Score C, Score D]
           ↓
  Model learns: "A and C were best, avoid B and D"
```

## 🎓 Why This Matters

**Traditional AI:** Trained on text → Copies patterns (good and bad)
**GRPO AI:** Trained with verification → Learns to be **correct**

This is why models like **DeepSeek R1** (trained with RL like GRPO) perform better than pure SFT models on reasoning tasks.

## 📝 Summary

1. **SFT** taught the model to reason in `<reasoning>` tags
2. **GRPO** teaches it to reason **correctly** by rewarding right answers
3. We use **GSM8K math problems** because they're verifiable
4. Three reward functions ensure **format + correctness**
5. Expected result: Fewer hallucinations, better logic

---

**Current Status:** Training 40 steps (~30 minutes) for refined demo quality.
**Full Training:** Would be 200-1000 steps for production quality.
