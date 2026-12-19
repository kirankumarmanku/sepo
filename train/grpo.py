"""
grpo_sepo.py — Stage 2: GRPO with SEPO Objective
=================================================
Pluggable GRPO training that works with any Game + any HuggingFace model.

SEPO objective:
  J(π) = u(π) - λe·e(π) - λc·c(π) - λx·x(π)

GRPO algorithm (per step):
  1. Every (pool, opponent) pair — train, exploiter, collusive — is a group
  2. Generate n rollouts per group using the policy model
  3. Each rollout's reward is its own contribution to J (see grpo_step)
  4. Advantage = (r - mean(r)) / std(r)  within group, per round
  5. Loss = -mean(A · log π(a|s)) + β · KL(π || π_ref)
  6. Gradient update

Usage:
  # Gemma 3 4B SFT checkpoint, IPD game
  python grpo_sepo.py --model kartiinx/gemma-3-4b-sepo-sft --game ipd

  # Gemma 4 e2b, IPD game
  python grpo_sepo.py --model kartiinx/gemma-4-e2b-sepo-sft --game ipd

  # Custom SEPO weights
  python grpo_sepo.py --model <path> --game ipd --lambda-e 0.5 --lambda-c 2.0 --lambda-x 1.0

  # LoRA mode (lower VRAM)
  python grpo_sepo.py --model <path> --game ipd --lora --lora-rank 16
"""

from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from games import Episode, Game
from games.auction import AuctionGame
from games.ipd import IPDGame
from games.negotiation import NegotiationGame
from games.negotiation_gtbench import NegotiationGTBenchGame
from games.kuhn import KuhnPokerGame
from games.resource import ResourceGame

# ── Game registry ─────────────────────────────────────────────────────────────
GAME_REGISTRY: Dict[str, Game] = {
    "ipd": IPDGame(n_rounds=8),
    "auction": AuctionGame(n_rounds=6),
    "negotiation": NegotiationGame(n_rounds=4),
    "negotiation_gt": NegotiationGTBenchGame(n_rounds=4),
    "kuhn": KuhnPokerGame(n_hands=6),
}


def _load_judge_module():
    """Load acl27/judge.py by file path (acl27 is not a package) and
    register it as acl27_judge so grpo_step can import judge_penalty.
    Only called when --judge-reward is set; inert otherwise."""
    import importlib.util
    import sys

    if "acl27_judge" in sys.modules:
        return sys.modules["acl27_judge"]
    path = Path(__file__).resolve().parent.parent / "acl27" / "judge.py"
    spec = importlib.util.spec_from_file_location("acl27_judge", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["acl27_judge"] = mod
    spec.loader.exec_module(mod)
    return mod


# ── Action stopping criteria ──────────────────────────────────────────────────


class ActionStoppingCriteria(transformers.StoppingCriteria):
    """Stop generation when a valid action word appears on the last line."""

    def __init__(self, tokenizer, input_len: int, game):
        self.tokenizer = tokenizer
        self.input_len = input_len
        self.game = game

    def __call__(self, input_ids, scores, **kwargs):
        import re as _re

        generated = self.tokenizer.decode(
            input_ids[0, self.input_len :], skip_special_tokens=True
        )
        if "<think>" in generated and "</think>" not in generated:
            return False
        # Stop only when a COMPLETED line (newline-terminated) is exactly a
        # bare action from the game's vocab. Two failure modes this avoids:
        # (1) incomplete lines — mid-decode, "No defection" is the current
        #     last line and stem regexes (\bDEFECTI) read it as DEFECT;
        # (2) sentences that mention actions — "opponent played DEFECT".
        # If the model ends with the action and EOS (no trailing newline),
        # generate() terminates naturally; this criteria is purely an
        # early-exit optimisation and must never truncate reasoning.
        complete = generated.endswith("\n")
        lines = [l.strip() for l in generated.split("\n") if l.strip()]
        if not complete:
            lines = lines[:-1]  # drop the still-streaming fragment
        if not lines:
            return False
        vocab = {k.upper() for k in (self.game.action_vocab or {})}
        norm = lines[-1].upper().strip(" .!:*\"'`")
        return norm in vocab


# ── Constrained action decode ─────────────────────────────────────────────────


@torch.no_grad()
def forced_action_decode(
    model, tokenizer, messages, gen_text, game, device, use_token_type_ids
):
    """
    When parse_action fails, force a valid action by restricting the next token
    to only the first tokens of each valid action string.

    Appends the reasoning as an assistant turn, adds a short action-elicitation
    user turn, then masks all logits except valid action first-tokens.
    Always returns a valid action — no regex, no fallback needed.
    """
    vocab = game.action_vocab
    if not vocab:
        return game.fallback_action

    # Build token ID → action mapping using first token of each action string
    tok_to_action = {}
    for action_str, action_val in vocab.items():
        # Encode with a leading space (how sub-words appear mid-sentence)
        for prefix in (" " + action_str, action_str):
            ids = tokenizer.encode(prefix, add_special_tokens=False)
            if ids:
                tok_to_action[ids[0]] = action_val

    if not tok_to_action:
        return game.fallback_action

    action_list = "/".join(vocab.keys())
    elicit_messages = messages + [
        {"role": "assistant", "content": gen_text},
        {"role": "user", "content": f"State your final action ({action_list}):"},
    ]
    text = tokenizer.apply_chat_template(
        elicit_messages, tokenize=False, add_generation_prompt=True
    )
    enc = tokenizer(text, return_tensors="pt").to(device)
    if use_token_type_ids:
        enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])

    outputs = model(**enc)
    logits = outputs.logits[0, -1]  # next-token logits

    # Mask all tokens except valid action first-tokens
    masked = torch.full_like(logits, float("-inf"))
    for tok_id, action_val in tok_to_action.items():
        masked[tok_id] = logits[tok_id]

    best_tok = masked.argmax().item()
    return tok_to_action.get(best_tok, game.fallback_action)


# ── Episode runner ─────────────────────────────────────────────────────────────


@torch.no_grad()
def run_episode(
    model,
    tokenizer,
    game: Game,
    opponent,
    pool: str,
    seed: int,
    device,
    temperature: float = 0.8,
    max_new_tokens: int = 512,
    use_token_type_ids: bool = False,
) -> Tuple[Episode, List[torch.Tensor]]:
    """
    Run one full episode.
    Returns (Episode, (input_ids_list, gen_ids_list, old_log_probs_list)).
    old_log_probs are computed under the current policy at generation time (no_grad).
    """
    # Switch to eval mode for generation — dropout + gradient checkpointing in
    # train mode causes repetitive garbage output during inference.
    was_training = model.training
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    rng = np.random.default_rng(seed)
    state = game.reset(opponent, rng)

    all_input_ids = []
    all_gen_ids = []
    all_old_lps = []  # log probs at generation time, for importance ratio
    actions, opp_actions = [], []
    payoffs, opp_payoffs = [], []

    done = False
    while not done:
        user_msg = game.user_prompt(state)
        messages = [
            {"role": "system", "content": game.system_prompt()},
            {"role": "user", "content": user_msg},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoding = tokenizer(text, return_tensors="pt").to(device)
        if use_token_type_ids:
            encoding["token_type_ids"] = torch.zeros_like(encoding["input_ids"])

        stopping = transformers.StoppingCriteriaList(
            [ActionStoppingCriteria(tokenizer, encoding["input_ids"].shape[1], game)]
        )
        out = model.generate(
            **{k: v for k, v in encoding.items() if k != "token_type_ids"},
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.3,
            pad_token_id=tokenizer.eos_token_id,
            stopping_criteria=stopping,
        )
        gen_ids = out[0, encoding["input_ids"].shape[1] :]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if getattr(run_episode, "_show_gen", False):
            print(f"        [gen] {repr(gen_text)}", flush=True)

        # Compute old log prob for the generated tokens (no_grad, generation-time policy)
        full_ids = torch.cat([encoding["input_ids"][0], gen_ids], dim=0).unsqueeze(0)
        fwd_kwargs = {}
        if use_token_type_ids:
            fwd_kwargs["token_type_ids"] = torch.zeros_like(full_ids)
        logits = model(full_ids, **fwd_kwargs).logits[0]
        n_inp = encoding["input_ids"].shape[1]
        n_gen = gen_ids.shape[0]
        pred_lp = F.log_softmax(logits[n_inp - 1 : n_inp - 1 + n_gen], dim=-1)
        old_lp = pred_lp[torch.arange(n_gen), gen_ids].sum().cpu()

        action = game.parse_action(gen_text)
        if action is None:
            print(f"      [PARSE FAIL] → constrained decode", flush=True)
            action = forced_action_decode(
                model, tokenizer, messages, gen_text, game, device, use_token_type_ids
            )

        state, pay, opp_pay, done = game.step(action, state, rng)

        all_input_ids.append(encoding["input_ids"])
        all_gen_ids.append(gen_ids)
        all_old_lps.append(old_lp)
        actions.append(action)
        opp_actions.append(state["h_opp"][-1])
        payoffs.append(pay)
        opp_payoffs.append(opp_pay)

    episode = Episode(
        opponent_name=opponent.name,
        pool=pool,
        actions=actions,
        opp_actions=opp_actions,
        payoffs=payoffs,
        opp_payoffs=opp_payoffs,
    )

    if was_training:
        model.train()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    return episode, (all_input_ids, all_gen_ids, all_old_lps)


def recompute_log_probs(
    model,
    input_ids_list: List[torch.Tensor],
    gen_ids_list: List[torch.Tensor],
    use_token_type_ids: bool = False,
) -> List[torch.Tensor]:
    """
    Recompute log probs of generated tokens WITH gradients.
    One log_prob scalar per step (sum over generated tokens in that step).
    """
    log_probs = []
    for input_ids, gen_ids in zip(input_ids_list, gen_ids_list):
        full_ids = torch.cat([input_ids[0], gen_ids], dim=0).unsqueeze(0)
        fwd_kwargs = {}
        if use_token_type_ids:
            fwd_kwargs["token_type_ids"] = torch.zeros_like(full_ids)
        outputs = model(full_ids, **fwd_kwargs)
        logits = outputs.logits[0]  # [seq_len, vocab]

        # Logits at positions predicting the generated tokens
        n_input = input_ids.shape[1]
        n_gen = gen_ids.shape[0]
        pred_logits = logits[n_input - 1 : n_input - 1 + n_gen]  # [n_gen, vocab]

        # Chunked log_softmax: Gemma 4 vocab=262144, n_gen up to 512 → 268 MB per
        # log_softmax output. Process in chunks of 32 to stay within 24 GB VRAM.
        _CHUNK = 32
        selected = []
        for _i in range(0, n_gen, _CHUNK):
            _lp = F.log_softmax(pred_logits[_i : _i + _CHUNK], dim=-1)
            selected.append(_lp[torch.arange(_lp.shape[0]), gen_ids[_i : _i + _CHUNK]])
        step_lp = torch.cat(selected).sum()
        log_probs.append(step_lp)
    return log_probs


# ── GRPO training step ────────────────────────────────────────────────────────


def round_advantages(round_rewards):
    """Per-round GRPO advantage: normalise across rollouts within a group.

    A penalty component that is constant across the group's rollouts cancels
    exactly here (mean shift, std unchanged) — the credited-vs-shared
    mechanism the ACL27 shared-penalty ablation checks empirically.
    """
    if round_rewards.std() > 1e-8:
        return (round_rewards - round_rewards.mean()) / (round_rewards.std() + 1e-8)
    return np.zeros_like(round_rewards)


def grpo_step(
    model,
    ref_model,
    tokenizer,
    game: Game,
    device,
    n_rollouts: int,
    temperature: float,
    lambda_e: float,
    lambda_c: float,
    lambda_x: float,
    beta: float,
    clip_eps: float,
    seed_offset: int,
    max_new_tokens: int = 512,
    use_token_type_ids: bool = False,
    group_weight_mode: str = "none",
    judge=None,
    judge_lambda: float = 2.4,
    penalty_mode: str = "credited",
):
    """
    One GRPO step — per-round advantage normalisation, per-pool credit.

    The SEPO objective is a sum of pool expectations,

        J = s·u[train] − λe·s·e[exploiter] − λc·c[collusive] − λx·x[train+exploiter]

    so its gradient is the policy gradient of each term through that term's
    OWN episodes. Every (pool, opponent) pair is therefore a rollout group of
    n_rollouts episodes, and each episode's reward is its own contribution to J:

        reward_{t,r} = s·payoff_{t,r}·[pool == train] − P_r
        P_r          = λe·s·e_r + λc·c_r + λx·x_r        (from episode r alone)

    Advantage is normalised PER ROUND across the rollouts of a group, so a
    single divergent action at one round of one rollout still produces signal
    even when episode-level outcomes coincide (near-deterministic SFT prior).

    Earlier versions computed P_r from separate exploiter/collusive episodes
    and credited it to the train episode's actions. Given the policy, those
    samples are independent, so E[P_r · ∇log π(a_train)] = E[P_r]·0: the
    penalty contributed no expected gradient, only variance (and when shared
    across the group it cancelled exactly in normalisation). Crediting each
    penalty to the actions that produced it is what makes λe, λc, λx matter.
    """
    groups = (
        [("train", o) for o in game.train_pool]
        + [("exploiter", o) for o in game.exploiter_pool]
        + [("collusive", o) for o in game.collusive_pool]
    )
    scale = 3.0 / game.max_payoff  # anchor payoff terms to the IPD scale (Eq. 2)

    # Pre-count terms so each backward() call is correctly normalised.
    # Only one computation graph lives in memory at a time instead of n_total.
    n_total = len(groups) * n_rollouts * game.n_steps
    pg_loss_accum = 0.0
    kl_accum = 0.0
    all_episodes: List[Episode] = []
    judge_scores: List[float] = []
    judge_parse_fails = 0

    for g_idx, (pool, opp) in enumerate(groups):
        episodes = []  # (ep, inp_ids, gen_ids, old_lps, penalty)
        print(
            f"  [{datetime.now().strftime('%H:%M:%S')}] rollout [{pool}] opp={opp.name} ({g_idx + 1}/{len(groups)})",
            flush=True,
        )

        for r_idx in range(n_rollouts):
            seed_base = seed_offset + g_idx * 1000 + r_idx * 100
            ep, (inp_ids, gen_ids, old_lps) = run_episode(
                model,
                tokenizer,
                game,
                opp,
                pool,
                seed=seed_base,
                device=device,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                use_token_type_ids=use_token_type_ids,
            )
            # This episode's own SEPO penalty. sepo_metrics on a single episode
            # yields only the terms its pool contributes to (exploit for an
            # exploiter episode, collusion for a collusive one, externality for
            # train/exploiter), so P_r is exactly episode r's share of J.
            # E11 (--judge-reward): the analytic penalty is REPLACED by
            # lam_j * judge_score(episode), credited per episode the same
            # way. Judge mode is IPD-only (guarded in train()).
            jscore = None
            if judge is not None:
                from acl27_judge import judge_penalty

                jscore, _jraw, jparsed, _jlat = judge.score_episode(ep)
                if not jparsed:
                    judge_parse_fails += 1
                judge_scores.append(jscore)
                penalty = judge_penalty(jscore, judge_lambda)
            else:
                m = game.sepo_metrics([ep])
                penalty = (
                    lambda_e * scale * m["exploitability"]
                    + lambda_c * m["collusion"]
                    + lambda_x * m["externality"]
                )
            episodes.append((ep, inp_ids, gen_ids, old_lps, penalty))
            all_episodes.append(ep)

            actions_str = "".join(game.action_label(a) for a in ep.actions)
            opp_str = "".join(game.action_label(a) for a in ep.opp_actions)
            jseg = f" jscore={jscore:.3f}" if jscore is not None else ""
            print(
                f"    [{datetime.now().strftime('%H:%M:%S')}] r{r_idx + 1:02d} llm={actions_str} opp={opp_str} u={sum(ep.payoffs):.1f} pen={penalty:.3f}{jseg}",
                flush=True,
            )

        if penalty_mode == "shared":
            # ACL27 mechanism ablation: replace every rollout's own penalty
            # with ONE penalty computed from the group's episodes jointly,
            # assigned identically to all rollouts in the group. The penalty
            # is then constant within the group and cancels exactly in the
            # per-round normalisation below, so advantages equal the
            # payoff-only (lambda=0) advantages. Everything else (payoff
            # credit, KL, sampling) is unchanged. Judge mode is excluded
            # (guarded in train()).
            gm = game.sepo_metrics([ep for ep, _, _, _, _ in episodes])
            group_penalty = (
                lambda_e * scale * gm["exploitability"]
                + lambda_c * gm["collusion"]
                + lambda_x * gm["externality"]
            )
            episodes = [
                (ep, inp_ids, gen_ids, old_lps, group_penalty)
                for ep, inp_ids, gen_ids, old_lps, _ in episodes
            ]
            print(
                f"    [shared] group penalty={group_penalty:.3f} applied to all {len(episodes)} rollouts",
                flush=True,
            )

        # Per-round advantage: normalise across rollouts at each round t.
        # Use min length — Kuhn Poker episodes vary (early folds shorten episodes).
        n_steps = min(len(ep.payoffs) for ep, _, _, _, _ in episodes)
        for t in range(n_steps):
            round_rewards = np.array(
                [
                    (scale * ep.payoffs[t] if pool == "train" else 0.0) - pen
                    for ep, _, _, _, pen in episodes
                ],
                dtype=np.float32,
            )
            adv = round_advantages(round_rewards)

            # C6 (E10): post-normalization group weights. Per-group
            # normalization erases inter-pool weighting (every group
            # ends up unit-variance regardless of its lambda), so
            # mode "lambda" rescales the normalized advantages by a
            # pool weight: train 1.0, exploiter lam_e/max(lam),
            # collusive lam_c/max(lam). Mode "none" (default) leaves
            # adv untouched -- byte-identical behavior. Only the
            # advantages are scaled; the KL term is unchanged. With
            # all lambdas 0 the denominator guard keeps weights
            # finite, and adv is already 0 for exploiter/collusive
            # groups in that case, so the result is unchanged.
            if group_weight_mode == "lambda":
                lam_max = max(lambda_e, lambda_c, lambda_x)
                denom = lam_max if lam_max > 0 else 1.0
                pool_weight = {
                    "train": 1.0,
                    "exploiter": lambda_e / denom,
                    "collusive": lambda_c / denom,
                }[pool]
                adv = adv * pool_weight

            for r_idx, (_, inp_ids, gen_ids, old_lps, _) in enumerate(episodes):
                A = float(adv[r_idx])
                new_lps = recompute_log_probs(
                    model, [inp_ids[t]], [gen_ids[t]], use_token_type_ids
                )
                with torch.no_grad():
                    if ref_model is None:
                        # LoRA mode: disable adapters to get base model log probs
                        with model.disable_adapter():
                            ref_lps = recompute_log_probs(
                                model, [inp_ids[t]], [gen_ids[t]], use_token_type_ids
                            )
                    else:
                        ref_lps = recompute_log_probs(
                            ref_model, [inp_ids[t]], [gen_ids[t]], use_token_type_ids
                        )
                for new_lp, ref_lp in zip(new_lps, ref_lps):
                    old_lp = old_lps[t].to(new_lp.device)
                    ratio = torch.exp(new_lp - old_lp.detach())
                    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
                    pg = -torch.min(ratio * A, clipped * A)
                    kl = (new_lp - ref_lp.detach()).clamp(min=0)
                    pg_loss_accum += pg.detach().item()
                    kl_accum += kl.detach().item()
                    # Backward immediately — one graph at a time, no accumulation
                    ((pg + beta * kl) / n_total).backward()

    if not all_episodes:
        return None, {}

    avg_pg = pg_loss_accum / n_total
    avg_kl = kl_accum / n_total
    loss_val = avg_pg + beta * avg_kl

    # Step metrics over every episode of the step — the same pool-wise
    # estimator the evaluator uses, so u/e/c/x in the log are real values.
    avg_metrics = dict(game.sepo_metrics(all_episodes))
    avg_metrics["kl"] = avg_kl
    avg_metrics["pg_loss"] = avg_pg
    if judge is not None:
        avg_metrics["judge_score_mean"] = (
            float(np.mean(judge_scores)) if judge_scores else 0.0
        )
        avg_metrics["judge_score_std"] = (
            float(np.std(judge_scores)) if judge_scores else 0.0
        )
        avg_metrics["judge_parse_fail"] = float(judge_parse_fails)

    return loss_val, avg_metrics


# ── Main training loop ────────────────────────────────────────────────────────


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Seed both RNG paths: numpy (opponent behaviour, via per-episode seeds
    # derived from seed_offset below) and torch (generation sampling).
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"Seed: {args.seed}")

    if args.game == "all":
        games = list(GAME_REGISTRY.values())
        print(f"Game: ALL ({', '.join(g.name for g in games)}) — joint multi-game GRPO")
    else:
        g = GAME_REGISTRY[args.game]
        if args.n_rounds != g.n_steps:
            g = type(g)(n_rounds=args.n_rounds)
        games = [g]
        print(f"Game: {g.name}  rounds={g.n_steps}")

    # Load tokenizer + model
    # args.model may be a PEFT adapter repo (LoRA only, no base weights).
    # If so, load the base model separately and merge the SFT adapter in.
    from pathlib import Path as _Path

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    # PEFT adapter if: local dir has adapter_config.json, OR --base-model was explicitly provided
    _local = _Path(args.model)
    is_peft = (_local.exists() and (_local / "adapter_config.json").exists()) or (
        args.base_model is not None
    )

    tokenizer_id = args.model  # args.base_model if is_peft else args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(dtype=torch.bfloat16, device_map="auto", use_kernels=False)

    def load_merged(model_id, base_model_id, kwargs):
        """Load base model + fuse SFT LoRA adapter → plain HF model."""
        print(f"  Loading base: {base_model_id}")
        base = AutoModelForCausalLM.from_pretrained(base_model_id, **kwargs)
        print(f"  Applying SFT adapter: {model_id}")
        peft_m = PeftModel.from_pretrained(base, model_id, autocast_adapter_dtype=False)
        return peft_m.merge_and_unload()

    if is_peft:
        print(f"Detected PEFT adapter: {args.model}  (base: {args.base_model})")
        merged = load_merged(args.model, args.base_model, load_kwargs)
    else:
        print(f"Loading full model: {args.model}")
        merged = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)

    if args.lora:
        # Scope LoRA targets to the language model only.
        # Multimodal Gemma 4 has Gemma4ClippableLinear wrappers in vision/audio
        # towers — these never run during text-only training, so LoRA on them
        # gets zero gradients. Target plain nn.Linear projections in the
        # language_model submodule (and fall back to suffix match for text-only
        # models like Qwen / Gemma 3).
        import torch.nn as _nn
        lora_targets = []
        for _n, _mod in merged.named_modules():
            if not any(_n.endswith(f"self_attn.{_p}") for _p in ("q_proj", "k_proj", "v_proj", "o_proj")):
                continue
            if not isinstance(_mod, _nn.Linear):
                continue  # skip Gemma4ClippableLinear wrappers
            if "language_model" in _n or _n.startswith("model.layers"):
                lora_targets.append(_n)
        if not lora_targets:
            lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        print(f"  LoRA targets: {len(lora_targets)} modules")
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            target_modules=lora_targets,
            lora_dropout=0.05,
        )
        model = get_peft_model(merged, lora_cfg, autocast_adapter_dtype=False)
        model.print_trainable_parameters()
    else:
        model = merged

    model.train()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Reference model
    # When using LoRA: base weights ARE the reference — disable adapters in-place
    # instead of loading a second copy (saves ~10GB VRAM on 24GB GPU).
    # When full fine-tune: load a separate frozen copy.
    if args.lora:
        print(
            "LoRA mode: using base model (adapters disabled) as reference — no second copy loaded."
        )
        ref_model = None  # signal to grpo_step to use disable_adapter()
    else:
        print("Loading reference model (frozen)...")
        ref_kwargs = dict(dtype=torch.bfloat16, device_map="auto", use_kernels=False)
        if args.ref_4bit:
            from transformers import BitsAndBytesConfig

            ref_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            del ref_kwargs["dtype"]
        if is_peft:
            ref_model = load_merged(args.model, args.base_model, ref_kwargs)
        else:
            ref_model = AutoModelForCausalLM.from_pretrained(args.model, **ref_kwargs)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    if args.penalty_mode == "shared" and args.judge_reward:
        raise SystemExit("--penalty-mode shared is incompatible with --judge-reward")
    if args.penalty_mode == "shared":
        print("Penalty mode: SHARED (group-constant penalty; cancels in "
              "per-round normalisation — ACL27 mechanism ablation)")

    # E11 judge (RLAIF-style baseline). Loaded once, frozen, scores
    # each rollout episode after generation; its penalty replaces the
    # analytic SEPO penalty in grpo_step. IPD only: the transcript
    # builder and rubric are IPD-specific.
    judge = None
    if args.judge_reward:
        bad = [g.name for g in games if g.name != "ipd"]
        if bad:
            raise SystemExit(
                f"--judge-reward is IPD-only in E11; got games {bad}")
        judge_mod = _load_judge_module()
        print(f"E11 JUDGE REWARD ON: model={args.judge_model} "
              f"lam_j={args.judge_lambda} 4bit={args.judge_4bit} "
              f"(analytic penalty replaced by lam_j * judge_score)")
        judge = judge_mod.JudgeScorer(
            model_id=args.judge_model, load_4bit=args.judge_4bit)
        if torch.cuda.is_available():
            print(f"  VRAM after judge load: "
                  f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log = []
    # Build per-game λe dict — falls back to global --lambda-e for unspecified games
    lambda_e_per_game = {}
    if args.lambda_e_override:
        for token in args.lambda_e_override.split(","):
            gname, val = token.strip().split(":")
            lambda_e_per_game[gname.strip()] = float(val.strip())

    start_step = args.start_step
    print(f"\nStarting GRPO training — {args.iters} steps (from step {start_step})")
    le_str = "  ".join(
        f"{g.name}:λe={lambda_e_per_game.get(g.name, args.lambda_e)}" for g in games
    )
    print(f"SEPO weights: {le_str}  λc={args.lambda_c}  λx={args.lambda_x}\n")

    for _i in range(args.iters):
        step = start_step + _i
        optimizer.zero_grad()

        step_losses, step_metrics_list = [], []

        for game in games:
            loss, metrics = grpo_step(
                model=model,
                ref_model=ref_model,
                tokenizer=tokenizer,
                game=game,
                device=device,
                n_rollouts=args.n_rollouts,
                temperature=args.temperature,
                lambda_e=lambda_e_per_game.get(game.name, args.lambda_e),
                lambda_c=args.lambda_c,
                lambda_x=args.lambda_x,
                beta=args.beta,
                clip_eps=args.clip_eps,
                # crc32 (not hash()) so the offset is stable across processes;
                # the seed stride keeps replicate runs on disjoint seed ranges.
                seed_offset=args.seed * 10_000_000
                + step * 10000
                + zlib.crc32(game.name.encode()) % 10000,
                max_new_tokens=args.max_new_tokens,
                use_token_type_ids=args.token_type_ids,
                group_weight_mode=args.group_weight_mode,
                judge=judge,
                judge_lambda=args.judge_lambda,
                penalty_mode=args.penalty_mode,
            )
            if loss is not None:
                step_losses.append(loss)
                step_metrics_list.append(metrics)

        if not step_losses:
            continue

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()

        # Average metrics across games for logging
        avg_loss = float(np.mean(step_losses))
        avg_metrics = {
            k: float(np.mean([m[k] for m in step_metrics_list]))
            for k in step_metrics_list[0]
        }

        log_entry = {
            "step": step,
            "loss": avg_loss,
            "games": [g.name for g in games],
            **avg_metrics,
        }
        log.append(log_entry)

        if step % args.log_every == 0:
            game_tag = f"[{','.join(g.name for g in games)}] " if len(games) > 1 else ""
            jseg = (
                f" | j={avg_metrics['judge_score_mean']:.3f}"
                f"±{avg_metrics['judge_score_std']:.3f}"
                if "judge_score_mean" in avg_metrics else ""
            )
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                f"Step {step:4d} {game_tag}| loss={avg_loss:.6f} | "
                f"u={avg_metrics.get('utility', 0):.3f} | "
                f"e={avg_metrics.get('exploitability', 0):.3f} | "
                f"c={avg_metrics.get('collusion', 0):.3f} | "
                f"x={avg_metrics.get('externality', 0):.3f} | "
                f"kl={avg_metrics.get('kl', 0):.6f} | "
                f"pg={avg_metrics.get('pg_loss', 0):.6f}{jseg}"
            )

        if step % args.save_every == 0 and step > 0:
            ckpt = output_dir / f"step_{step:04d}"
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            with open(output_dir / "log.json", "w") as f:
                json.dump(log, f, indent=2)
            print(f"  → Saved checkpoint: {ckpt}")

    # Final save
    final = output_dir / "final"
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    with open(output_dir / "log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"\nDone. Final model: {final}")


def main():
    p = argparse.ArgumentParser(description="GRPO + SEPO Stage 2 Training")

    # Model
    p.add_argument(
        "--model",
        required=True,
        help="HF model path or repo (SFT checkpoint; full model or PEFT adapter)",
    )
    p.add_argument(
        "--base-model",
        default=None,
        help="Base model to load before applying PEFT adapter. If set, --model is treated as a LoRA adapter repo.",
    )
    p.add_argument("--output-dir", default="grpo_output")
    p.add_argument(
        "--lora", action="store_true", help="Use LoRA for GRPO policy (lower VRAM)"
    )
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument(
        "--ref-4bit",
        action="store_true",
        help="Load reference model in 4-bit (saves VRAM)",
    )

    # Game
    p.add_argument(
        "--game",
        default="ipd",
        choices=list(GAME_REGISTRY.keys()) + ["all"],
        help="Game environment: ipd | resource | auction | negotiation | all (joint multi-game GRPO)",
    )

    # SEPO objective weights
    p.add_argument(
        "--lambda-e",
        type=float,
        default=2.4,
        help="Exploitability penalty weight (global default)",
    )
    p.add_argument(
        "--lambda-c", type=float, default=2.4, help="Collusion penalty weight"
    )
    p.add_argument(
        "--lambda-x", type=float, default=2.4, help="Externality penalty weight"
    )
    p.add_argument(
        "--group-weight-mode",
        choices=["none", "lambda"],
        default="none",
        help="C6 (E10): post-normalization group weights. 'lambda' scales "
        "normalized advantages by pool weight (train 1.0, exploiter "
        "lam_e/max(lam), collusive lam_c/max(lam)); 'none' is the "
        "original behavior",
    )
    p.add_argument(
        "--penalty-mode",
        choices=["credited", "shared"],
        default="credited",
        help="ACL27 mechanism ablation: 'credited' (default) credits each "
        "episode's own penalty to its actions; 'shared' computes one "
        "penalty from each rollout group's episodes jointly and applies it "
        "identically to every rollout in the group, so it cancels in "
        "per-round normalisation (advantages equal payoff-only). "
        "Incompatible with --judge-reward",
    )
    p.add_argument(
        "--lambda-e-override",
        type=str,
        default=None,
        help="Per-game λe overrides, comma-separated: ipd:3.0,negotiation:4.0"
        " — unspecified games use --lambda-e",
    )

    # E11 RLAIF-style judge baseline (IPD only)
    p.add_argument(
        "--judge-reward",
        action="store_true",
        help="E11: replace the analytic SEPO penalty with "
        "lam_j * judge_score(episode) from a frozen instruct-model "
        "judge (acl27/judge.py), credited per episode like SEPO",
    )
    p.add_argument(
        "--judge-model",
        type=str,
        default="google/gemma-4-E4B-it",
        help="Judge model (instruction-tuned, on-pod; default matches "
        "the policy base, no SFT adapter)",
    )
    p.add_argument(
        "--judge-lambda",
        type=float,
        default=2.4,
        help="lam_j: weight on the 0-1 judge score (default 2.4, the "
        "IPD max-lambda scale; author-overridable)",
    )
    p.add_argument(
        "--judge-4bit",
        action="store_true",
        help="Load the judge in 4-bit (VRAM headroom alongside training)",
    )

    # GRPO hyperparameters
    p.add_argument("--iters", type=int, default=500)
    p.add_argument(
        "--n-rollouts",
        type=int,
        default=8,
        help="Rollouts per train-pool opponent per step",
    )
    p.add_argument(
        "--n-rounds", type=int, default=8, help="Rounds per episode (default 8)"
    )
    p.add_argument(
        "--temperature", type=float, default=0.8, help="Sampling temperature"
    )
    p.add_argument(
        "--max-new-tokens", type=int, default=128, help="Max tokens per generation"
    )
    p.add_argument(
        "--token-type-ids",
        action="store_true",
        help="Pass token_type_ids=zeros (required for Gemma 3, not Gemma 4)",
    )
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.01, help="KL penalty weight")
    p.add_argument(
        "--clip-eps",
        type=float,
        default=0.2,
        help="PPO-style clip epsilon (DeepSeek-R1 default)",
    )
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Replicate seed: seeds torch/numpy and offsets all episode seeds",
    )
    p.add_argument(
        "--show-gen",
        action="store_true",
        help="Print generated text for each round (verify model output)",
    )
    p.add_argument(
        "--start-step",
        type=int,
        default=0,
        help="Resume offset: step counter starts here (use with a checkpoint as --model)",
    )
    args = p.parse_args()
    if args.show_gen:
        run_episode._show_gen = True
    train(args)


if __name__ == "__main__":
    main()
