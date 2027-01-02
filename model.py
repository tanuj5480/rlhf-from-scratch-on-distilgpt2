"""
RLHF from Scratch on DistilGPT2

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_distilgpt2_tokenizer
def load_distilgpt2_tokenizer(model_name="sshleifer/tiny-gpt2"):
    # TODO: load and return the Hugging Face tokenizer for the given model name.
    from transformers import AutoTokenizer, AutoModelForCausalLM

    # 2. Load the tokenizer and the model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer

# Step 2 - load_distilgpt2_model
def load_distilgpt2_model(model_name="sshleifer/tiny-gpt2"):
    # TODO: load a causal LM by name and return it in eval mode

    from transformers import AutoTokenizer, AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return model

# Step 3 - set_pad_token_to_eos
def set_pad_token_to_eos(tokenizer):
    # TODO: assign tokenizer.pad_token = tokenizer.eos_token and return the tokenizer

    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

# Step 4 - generate_and_decode
def generate_and_decode(model, tokenizer, prompt, max_new_tokens=8):
    # TODO: tokenize prompt, generate continuation greedily, decode and return as a string
    token_prompt = tokenizer(prompt, return_tensors="pt")
    out = model.generate(**token_prompt, max_new_tokens = max_new_tokens, do_sample=False, max_length=None )

    return ' '.join(tokenizer.decode(out, skip_special_tokens=True))

# Step 5 - greedy_decode
import torch

def greedy_decode(logits):
    """Return the argmax token id from a single-row logits vector."""
    # TODO: return the token id with the largest logit as a Python int
    return torch.argmax(logits, axis=-1).item()

# Step 6 - sample_with_temperature
def sample_with_temperature(logits, temperature):
    # TODO: rescale logits by temperature, softmax, and sample one token id
    torch.manual_seed(42)

    new_logits = logits/temperature
    new_logits_sf = torch.softmax(new_logits, dim=0)
    return torch.multinomial(new_logits_sf, num_samples=1).item()

# Step 7 - top_k_filter
def top_k_filter(logits, k):
    # TODO: keep the k largest entries of logits and set the rest to -inf.

    if k >= len(logits):
        return logits
    values, indices = torch.topk(logits, k=k)
    min_val = values[-1]
    new_logits = torch.where(logits >= min_val, logits, float('-inf'))

    return new_logits

# Step 8 - top_p_filter
def top_p_filter(logits, p):
    # TODO: mask logits outside the smallest cumulative-probability nucleus of size p.
    # logits_sort = np.argsort(logits)
    import collections
    from scipy.special import log_softmax

    logits_sm = np.exp(log_softmax(logits, axis=-1))
    
    logits_prob = logits_sm/np.sum(logits_sm)
    print (logits_prob)
    logits_cummsum = np.cumsum(logits_prob, axis=-1)
    logits_flag = logits_cummsum > p
    
    logits_flag[1:] = logits_flag[:-1].copy()
    logits_flag[0] = False
    # print (logits_cummsum, logits_flag)
    filtered_logits = logits.copy()
    filtered_logits[logits_flag] = -np.inf

    return filtered_logits

# Step 9 - build_synthetic_instruction_dataset
def build_synthetic_instruction_dataset():
    # TODO: return a small in-memory list of {'prompt', 'response'} dicts for SFT
    lst = []
    
    lst.append({'prompt':'does shoes belong in shoes texonomy or apparel', 'response': 'it belongs in shoes'})
    lst.append({'prompt':'does tshirt belong in shoes texonomy or apparel', 'response': 'it belongs in apparel'})
    lst.append({'prompt':'does scarf belong in accessories texonomy or apparel', 'response': 'it belongs in accessories'})
    lst.append({'prompt':'does socks belong in accessories texonomy or apparel', 'response': 'it belongs in accessories'})

    return lst

# Step 10 - format_example
def format_example(example):
    # TODO: render {'prompt','response'} into one training string with role markers
    return f"### Instruction:\n{example['prompt']}\n\n### Response:\n{example['response']}"

# Step 11 - apply_template
def apply_template(examples):
    # TODO: apply format_example to each item in examples and return the list of strings.
    lst = []
    for elem in examples:
        lst.append(format_example(elem))
    
    return lst

# Step 12 - tokenize_example
def tokenize_example(tokenizer, text, max_length=64):
    # TODO: encode `text` with truncation at max_length, no padding, return list[int]
    token = tokenizer(text, max_length = max_length)
    # print (token)
    return token['input_ids']

# Step 13 - build_labels
def build_labels(input_ids):
    import copy
    # TODO: return a fresh list equal to input_ids to serve as next-token labels
    return copy.deepcopy(input_ids)

# Step 14 - mask_prompt_labels
def mask_prompt_labels(labels, prompt_length):
    # TODO: replace the first prompt_length entries of labels with -100 and return the new list

    return [-100 if i < prompt_length else elem for i, elem in enumerate(labels)]

# Step 15 - pad_batch
def pad_batch(sequences, pad_id):
    # TODO: right-pad a list of token id sequences to the longest length using pad_id
    max_len = max([len(elem) for i, elem in enumerate(sequences)])
    return [elem + [pad_id]*(max_len - len(elem)) for i, elem in enumerate(sequences)]

# Step 16 - make_attention_mask
def make_attention_mask(padded_ids, pad_id):
    # TODO: return a same-shape 0/1 mask with 1 where token != pad_id else 0
    lst = []
    for i, elem in enumerate(padded_ids):
        tmp = []
        for ch in elem:
            tmp.append(1- int(ch == pad_id))
        lst.append(tmp)
    return lst

# Step 17 - collate_lm_batch
def collate_lm_batch(batch, pad_id):
    # TODO: pad input_ids and labels, build attention mask, return dict of LongTensors
    # import numpy as np
    input_batches = []
    label_batches = []
    for i, elem in enumerate(batch):
        input_batches.append(elem['input_ids'])
        label_batches.append(elem['labels'])

    # print (pad_batch(input_batches, pad_id))
    # print (make_attention_mask(label_batches, -100))
    inputs = pad_batch(input_batches, pad_id)
    labelled = pad_batch(label_batches, -100)
    attenion_mask = make_attention_mask(inputs, pad_id)

    return {'input_ids': torch.tensor(inputs)
                ,'labels': torch.tensor(labelled)
                ,'attention_mask': torch.tensor(attenion_mask)
            }

# Step 18 - iterate_minibatches
def iterate_minibatches(examples, batch_size, seed=0):
    # TODO: yield shuffled minibatches of size batch_size from examples (deterministic per seed).
    import random
    random.seed(seed)  # Set the random seed
    random.shuffle(examples)
    
    lst = []
    i = 0
    while i<len(examples):
        lst.append(examples[i:i+batch_size])
        i+= batch_size

    return lst

# Step 19 - train_val_split
def train_val_split(examples, val_ratio=0.2, seed=0):
    # TODO: deterministically split examples into (train, val) using seed and val_ratio
    import random
    import math
    random.seed(seed)  # Set the random seed
    random.shuffle(examples)

    train_rec = math.ceil(len(examples)*(1.0-val_ratio))
    train = examples[:train_rec]
    val = examples[train_rec:]
    # print (train_rec)
    return train, val

# Step 20 - shift_logits_and_labels
def shift_logits_and_labels(logits, labels):
    # TODO: drop the last logit position and the first label position so token t predicts t+1
    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_labels = labels[:, 1:].contiguous()
    return shifted_logits, shifted_labels

# Step 21 - cross_entropy_loss
import torch
import torch.nn.functional as F

def cross_entropy_loss(shift_logits, shift_labels):
    """Mean next-token cross-entropy, ignoring label positions equal to -100."""
    # TODO: reduce (B, T-1, V) logits and (B, T-1) labels to a scalar loss tensor.
    return torch.nn.functional.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

# Step 22 - adamw_update
import torch

def adamw_update(param, grad, state, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
    """Apply one in-place AdamW step to `param` using `grad` and persistent `state`."""
    # TODO: initialize state on first call, then update moments and apply the decoupled AdamW step
    if "step" not in state:
        state['step'] = 0
        state['m'] = torch.zeros_like(param)
        state['v'] = torch.zeros_like(param)

    beta1, beta2 = betas[0], betas[1]
    # 1. Update step count
    state["step"] += 1
    t = state["step"]

    # 2. Apply decoupled weight decay in-place
    if weight_decay != 0:
        param.mul_(1.0 - lr * weight_decay)

    # 3. Update moving averages of gradients (in-place)
    m = state["m"]
    v = state["v"]

    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

    # 4. Compute bias correction factors
    bias_correction1 = 1.0 - beta1**t
    bias_correction2 = 1.0 - beta2**t

    # 5. Compute corrected step size
    step_size = lr / bias_correction1
    denom = (v.sqrt() / (bias_correction2**0.5)).add_(eps)

    # 6. Apply adaptive step to parameter in-place
    param.addcdiv_(m, denom, value=-step_size)

# Step 23 - linear_warmup_schedule
def linear_warmup_schedule(step, warmup_steps):
    # TODO: return a linear warmup multiplier in [0, 1] given the current step and warmup window.
    import numpy as np
    if warmup_steps == 0:
        return 1
    return np.min([(1.0*step)/warmup_steps, 1])

# Step 24 - clip_grad_norm
def clip_grad_norm(grads, max_norm):
    # TODO: compute the global L2 norm of grads and rescale in place if it exceeds max_norm.
    total_norm_sq = sum(g.detach().pow(2).sum() for g in grads if g is not None)
    global_norm = total_norm_sq.sqrt()


    if global_norm > max_norm:
        for grad in grads:
            if grad is not None:
                grad.mul_(max_norm/global_norm)

    return global_norm

# Step 25 - accumulate_gradients
import torch

def accumulate_gradients(grad_list):
    """Average a list of equally-shaped gradient tensors across micro-batches."""
    # TODO: average a list of equally-shaped gradient tensors and return the mean tensor
    return torch.stack(grad_list).mean(dim=0)

# Step 26 - sft_train_step
import torch

def sft_train_step(model, batch, optimizer):
    """Run one SFT forward/backward/step and return the loss as a float."""
    # TODO: forward the batch, compute shifted cross-entropy loss, backprop, step optimizer
    optimizer.zero_grad()
    outputs = model(batch['input_ids'])
    if isinstance(outputs, tuple):
        logits = outputs[0]
    elif hasattr(outputs, 'logits'):  # For Hugging Face wrapper objects
        logits = outputs.logits
    else:
        logits = outputs

    # print (logits)
    shifted_logits, shifted_labels = shift_logits_and_labels(logits, batch['labels'])
    loss = cross_entropy_loss(shifted_logits, shifted_labels)
    loss.backward()
    optimizer.step()
    
    return loss.item()

# Step 27 - evaluate_loss
import torch

def evaluate_loss(model, batches):
    """Mean LM loss over validation batches, no grad."""
    # TODO: iterate batches under no_grad, shift logits/labels, average cross-entropy.
    cnt = 0
    total_loss = 0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            outputs = model(batch['input_ids'])
            if isinstance(outputs, tuple):
                logits = outputs[0]
            elif hasattr(outputs, 'logits'):  # For Hugging Face wrapper objects
                logits = outputs.logits
            else:
                logits = outputs
            shifted_logits, shifted_labels = shift_logits_and_labels(logits, batch['labels'])
            loss = cross_entropy_loss(shifted_logits, shifted_labels)
            
            total_loss += loss.item()
            cnt+=1

    return total_loss/cnt if cnt > 0 else 0.0

# Step 28 - lora_delta
def lora_delta(A, B, alpha, r):
    # TODO: build the scaled low-rank weight update from factors A and B.
    return (alpha / r ) * (B @ A)

# Step 29 - lora_linear_forward
def lora_linear_forward(x, base_weight, A, B, alpha, r, bias=None):
    # TODO: return x @ (base_weight + lora_delta).T (+ bias) using lora_delta(A, B, alpha, r)
    ld = lora_delta(A, B, alpha, r)
    out = x @ (base_weight + ld).T

    if bias is not None:
        return out + bias
    return out

# Step 30 - init_lora_weights
import torch

def init_lora_weights(in_features, out_features, r, seed=0):
    """Return (A, B) LoRA factors with random A and zero B so the initial delta is zero."""
    # TODO: seed torch, build A of shape (r, in_features) and B of shape (out_features, r)
    torch.manual_seed(seed)
    return torch.randn((r, in_features)) * 0.01, torch.zeros((out_features, r))

# Step 31 - freeze_base_params
def freeze_base_params(model):
    # TODO: set requires_grad=False on every base parameter, leaving LoRA adapters trainable.
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
        else:    
            param.requires_grad = False

    return model

# Step 32 - count_trainable_params
def count_trainable_params(model):
    # TODO: sum p.numel() over parameters with requires_grad=True

    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Step 33 - merge_lora
def merge_lora(base_weight, lora_a, lora_b, scaling):
    # TODO: fold the scaled low-rank update B @ A back into the base weight matrix.
    return base_weight + scaling * (lora_b @ lora_a)

# Step 34 - build_synthetic_preference_dataset
def build_synthetic_preference_dataset(num_examples=8, seed=0):
    # TODO: return a list of {'prompt','chosen','rejected'} dicts of length num_examples.
    lst = []

    for i in range(num_examples):
        dct = {}
        dct['prompt'] = 'What is the capital of France?'
        dct['chosen'] = 'The capital of France is Paris.'
        dct['rejected'] = 'I do not know.'

        lst.append(dct)

        dct = {}
        dct['prompt'] = 'What is 2 + 2?'
        dct['chosen'] = '2 + 2 equals 4.'
        dct['rejected'] = '2 + 2 equals 5.'
        lst.append(dct)

    return lst

# Step 35 - format_preference
def format_preference(example):
    # TODO: return a dict with 'chosen_text' and 'rejected_text' built from the prompt and each answer.
    return {'chosen_text': example['prompt'] +' '+ example['chosen']
            , 'rejected_text': example['prompt'] +' '+ example['rejected']
            }

# Step 36 - reward_head_forward
import torch

def reward_head_forward(hidden_state, weight, bias):
    """Map a final hidden state to a scalar reward via a linear projection."""
    # TODO: project hidden_state (B, D) through weight (D,) plus scalar bias to get (B,) rewards
    w = weight.squeeze()
    return hidden_state @ w + bias

# Step 37 - pairwise_reward_loss
import torch
import torch.nn.functional as F

def pairwise_reward_loss(chosen_reward, rejected_reward):
    """Bradley-Terry pairwise loss: mean(-log_sigmoid(chosen - rejected))."""
    # TODO: return the mean negative log-sigmoid of (chosen_reward - rejected_reward)
    return -1*F.logsigmoid(chosen_reward - rejected_reward).mean()

# Step 38 - reward_bce_loss
import numpy as np

def reward_bce_loss(chosen_reward, rejected_reward):
    # TODO: BCE-style reward loss with chosen as positives and rejected as negatives.
    chosen = np.asarray(chosen_reward)
    rejected = np.asarray(rejected_reward)

    loss_chosen = np.logaddexp(0, -chosen)
    
    # 2. BCE for Rejected (target = 0): -1 * log(1 - sigmoid(rejected))
    loss_rejected = np.logaddexp(0, rejected)
    
    # 3. Combine and average over all individual predictions
    # (2 items per pair, so total elements = 2 * len(chosen))
    total_loss = np.sum(loss_chosen) + np.sum(loss_rejected)
    mean_loss = total_loss / (2 * len(chosen))
    return round(float(mean_loss), 4)

# Step 39 - pairwise_accuracy
import torch

def pairwise_accuracy(chosen_reward, rejected_reward):
    """Fraction of pairs where chosen_reward > rejected_reward."""
    # TODO: return the fraction of pairs where chosen strictly beats rejected
    return torch.sum(chosen_reward>rejected_reward)/chosen_reward.shape[0]

# Step 40 - reward_train_step
import torch

def reward_train_step(model, reward_head, batch, optimizer):
    # TODO: forward chosen+rejected, score last token, compute loss/acc, step optimizer

    optimizer.zero_grad()
    # 1. Forward passes return sequence matrices: (B, T, D)
    chosen_outputs = model(batch['chosen_input_ids'])
    rejected_outputs = model(batch['rejected_input_ids'])
    
    # Unpack if the model returns a tuple or HF object
    if isinstance(chosen_outputs, tuple):
        chosen_hidden = chosen_outputs[0]
        rejected_hidden = rejected_outputs[0]
    else:
        chosen_hidden = chosen_outputs
        rejected_hidden = rejected_outputs
        
    # 2. CRITICAL: Extract the final token position hidden state: (B, D)
    chosen_terminal = chosen_hidden[:, -1, :]
    rejected_terminal = rejected_hidden[:, -1, :]

    # 3. Extract linear projection parameters directly from your reward head module
    weight = reward_head.weight
    bias = reward_head.bias
    
    # 4. Score the hidden states to get scalar rewards for both sequences
    # (Using the robust projection function we built earlier)
    chosen_rewards = reward_head_forward(chosen_terminal, weight, bias)
    rejected_rewards = reward_head_forward(rejected_terminal, weight, bias)
    
    # 5. Compute preference ranking metrics
    reward_loss = pairwise_reward_loss(chosen_rewards, rejected_rewards)
    reward_accuracy = pairwise_accuracy(chosen_rewards, rejected_rewards)

    reward_loss.backward()
    optimizer.step()
    
    return {'loss': reward_loss.item(), 'accuracy': reward_accuracy.item()}

# Step 41 - sequence_logprob
import torch
import torch.nn.functional as F

def sequence_logprob(logits, token_ids):
    """Sum log probabilities of the selected tokens along the sequence dimension."""
    # TODO: return a scalar tensor equal to sum_t log_softmax(logits)[t, token_ids[t]]
    log_probs = F.log_softmax(logits, dim=-1)
    selected_log_probs = log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)
    return selected_log_probs.sum()

# Step 42 - per_token_kl
import numpy as np

def per_token_kl(policy_logprobs, ref_logprobs):
    """Per-token KL estimate between policy and reference log-probs."""
    # TODO: return the per-token KL contribution used in the PPO penalty
    return policy_logprobs - ref_logprobs

# Step 43 - compute_returns
import numpy as np

def compute_returns(rewards, gamma=0.99):
    """Return the discounted return at each timestep as a 1D numpy array."""
    # TODO: turn a per-timestep reward sequence into discounted returns
    rev_rev = rewards[::-1]
    res = []
    res.append(rev_rev[0])
    for i in range(1,len(rewards)):
        val = rev_rev[i] + gamma * res[i-1]
        res.append(val)

    return res[::-1]

# Step 44 - gae_advantages
def gae_advantages(rewards, values, gamma=0.99, lam=0.95):
    # TODO: compute GAE advantages of shape (T,) from rewards (T,) and values (T+1,)
    rew_r = torch.flip(rewards, dims=[0])
    values_r = torch.flip(values, dims=[0])

    at = 0
    gae = []
    for i in range(1, len(values)):
        delta_i = rew_r[i-1] + gamma * values_r[i-1] - values_r[i]
        at = delta_i + gamma * lam * at
        gae.append(at)

    return torch.stack(gae[::-1])

# Step 45 - policy_ratio
import torch

def policy_ratio(new_logprobs, old_logprobs):
    """Return the PPO importance ratio exp(new - old) elementwise."""
    # TODO: exponentiate the difference between new and old log probabilities
    return torch.exp(new_logprobs - old_logprobs)

# Step 46 - clipped_surrogate
import torch

def clipped_surrogate(ratio, advantages, clip_eps=0.2):
    """PPO clipped surrogate loss (scalar tensor to minimize)."""
    # TODO: combine ratio and advantages via the PPO clipped objective and return a scalar loss
    return -1*torch.mean( torch.min(ratio*advantages, torch.clip(ratio, 1-clip_eps, 1+ clip_eps)*advantages) )

# Step 47 - value_function_loss
import torch

def value_function_loss(values, returns):
    """Mean squared error between predicted values and target returns."""
    # TODO: compute mean((values - returns) ** 2) as a scalar tensor
    return torch.mean((values - returns) ** 2)

# Step 48 - entropy_bonus
import torch

def entropy_bonus(logits):
    """Return mean categorical entropy of the distribution defined by `logits` over the last axis."""
    # TODO: softmax over the vocab axis, compute -sum(p * log p), then average.
    lg_p = torch.nn.functional.log_softmax(logits, dim=-1)
    p = torch.exp(lg_p)
    
    return torch.mean( -1*torch.sum( p * lg_p, dim=-1))

# Step 49 - ppo_loss
import torch

def ppo_loss(ratio, advantages, values, returns, logits, clip_eps=0.2, vf_coef=0.5, ent_coef=0.01):
    # TODO: combine clipped surrogate, value loss, and entropy bonus into the full PPO loss dict.
    clipped_surr = clipped_surrogate(ratio, advantages, clip_eps)
    value_function_lss = value_function_loss(values, returns)
    ent_bonus = entropy_bonus(logits)

    combined_loss = clipped_surr + vf_coef * value_function_lss - ent_coef * ent_bonus
    return {'entropy': ent_bonus
            , 'loss': combined_loss
            , 'policy_loss': clipped_surr
            , 'value_loss': value_function_lss
            }

# Step 50 - kl_penalized_reward
import torch

def kl_penalized_reward(reward, kl, beta=0.1):
    """Return reward shaped by a KL penalty against a reference policy."""
    # TODO: combine the reward model score with a beta-weighted KL penalty
    return reward - beta * kl

# Step 51 - batch_sequence_logprob
import torch
import torch.nn.functional as F

def batch_sequence_logprob(logits, token_ids, attention_mask=None):
    # TODO: return a (B,) tensor of summed token log probabilities, respecting attention_mask.
    log_probs = F.log_softmax(logits, dim=-1)
    selected_log_probs = log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)
    if attention_mask is not None:
        selected_log_probs = selected_log_probs * attention_mask.to(selected_log_probs.dtype)
    
    return selected_log_probs.sum(dim=-1)

# Step 52 - dpo_logratios
import torch

def dpo_logratios(policy_chosen_logps, policy_rejected_logps):
    """Return policy_chosen_logps - policy_rejected_logps elementwise."""
    # TODO: compute the policy log-ratio used inside the DPO objective
    return policy_chosen_logps - policy_rejected_logps

# Step 53 - dpo_ref_logratios
import torch

def dpo_ref_logratios(ref_chosen_logps, ref_rejected_logps):
    # TODO: return per-example chosen minus rejected reference log probabilities
    return ref_chosen_logps - ref_rejected_logps

# Step 54 - dpo_loss
import torch
import torch.nn.functional as F

def dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """Return the DPO loss as a scalar torch tensor."""
    # TODO: combine policy and reference log-ratios into the DPO log-sigmoid loss
    dpo_logratio = dpo_logratios(policy_chosen_logps, policy_rejected_logps)
    dpo_ref_logratio = dpo_ref_logratios(ref_chosen_logps, ref_rejected_logps)

    return -1* torch.mean(F.logsigmoid(beta * (dpo_logratio - dpo_ref_logratio) ))

# Step 55 - ipo_loss
import torch

def ipo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    # TODO: regress (policy_logratios - ref_logratios) toward the IPO target 1/(2*beta)
    dpo_logratio = dpo_logratios(policy_chosen_logps, policy_rejected_logps)
    dpo_ref_logratio = dpo_ref_logratios(ref_chosen_logps, ref_rejected_logps)

    h = dpo_logratio - dpo_ref_logratio
    return torch.mean( (h - 1 / (2*beta))**2 )

# Step 56 - kto_loss
import torch

def kto_loss(policy_logps, ref_logps, labels, beta=0.1):
    # TODO: implement KTO loss for unpaired desirable/undesirable examples.

    is_desirable = labels > 0

    r = beta * (policy_logps - ref_logps)
    new_r = torch.where(is_desirable, r, -1* r) 
    l = 1 - torch.sigmoid(new_r)

    return torch.mean(l)

