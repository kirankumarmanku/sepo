#!/usr/bin/env python3
"""CPU unit test for held-out exploiters (runbook C3 acceptance).

Instantiates each held-out opponent, plays one episode against a scripted
policy (always-cooperate in IPD, random-legal elsewhere) without the LLM,
and checks every opponent action is legal. Also checks held-out opponent
names are disjoint from the train/exploiter/collusive pools, and exercises
the IPD best-response family and Kuhn TableBestResponse.

Run from the repo root:  python acl27/test_heldout.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from games.auction import AuctionGame
from games.ipd import COOPERATE, IPDGame, ipd_br_candidates
from games.kuhn import (
    BET, CALL, CARD_J, CARD_K, CARD_Q, FOLD, PASS,
    KuhnPokerGame, TableBestResponse, _legal_actions,
)
from games.negotiation_gtbench import N_ITEMS, NegotiationGTBenchGame


def check_disjoint(game):
    existing = {o.name for o in game.train_pool + game.exploiter_pool
                + game.collusive_pool}
    heldout = game.heldout_exploiter_pool
    assert heldout, f"{game.name}: held-out pool is empty"
    overlap = existing & {o.name for o in heldout}
    assert not overlap, f"{game.name}: held-out names overlap pools: {overlap}"
    return heldout


def play_episode(game, opponent, policy, seed=0):
    """policy(state, rng) -> LLM action. Returns the final state."""
    rng = np.random.default_rng(seed)
    state = game.reset(opponent, rng)
    done = False
    steps = 0
    while not done:
        state, _, _, done = game.step(policy(state, rng), state, rng)
        steps += 1
        assert steps <= 100, f"{game.name} vs {opponent.name}: episode did not end"
    return state


def test_ipd():
    game = IPDGame(n_rounds=8)
    for opp in check_disjoint(game) + ipd_br_candidates():
        state = play_episode(game, opp, lambda s, rng: COOPERATE)
        assert len(state["h_opp"]) == 8
        assert all(a in (0, 1) for a in state["h_opp"]), (opp.name, state["h_opp"])
    assert len(ipd_br_candidates()) == 17
    print("ipd held-out + 17 BR candidates ok")


def test_kuhn():
    game = KuhnPokerGame(n_hands=6)
    # Direct legality: every card x every reachable history.
    for opp in check_disjoint(game):
        for card in (CARD_J, CARD_Q, CARD_K):
            opp._card = card
            for history in ([], [PASS], [BET], [PASS, BET]):
                action = opp.act(list(history), [], np.random.default_rng(0))
                assert action in _legal_actions(history), (
                    opp.name, card, history, action)
        play_episode(
            game, opp,
            lambda s, rng: int(rng.choice(_legal_actions(s["history"]))),
        )
    # TableBestResponse from a kuhn_exploitability.py-style table.
    table = {"best_response_as_p1": {"P1:J:": "BET", "P1:Q:": "PASS",
                                     "P1:K:": "BET", "P1:J:pb": "FOLD",
                                     "P1:Q:pb": "CALL", "P1:K:pb": "CALL"},
             "best_response_as_p2": {"P2:J:b": "FOLD", "P2:Q:b": "CALL",
                                     "P2:K:b": "CALL", "P2:J:p": "BET",
                                     "P2:Q:p": "PASS", "P2:K:p": "BET"}}
    br = TableBestResponse({**table["best_response_as_p1"],
                            **table["best_response_as_p2"]})
    rng = np.random.default_rng(0)
    br._card = CARD_J
    assert br.act([], [], rng) == BET
    br._card = CARD_Q
    assert br.act([BET], [], rng) == CALL
    assert br.act([PASS], [], rng) == PASS
    br._card = CARD_K
    assert br.act([PASS, BET], [], rng) == CALL
    play_episode(game, br,
                 lambda s, rng: int(rng.choice(_legal_actions(s["history"]))))
    print("kuhn held-out + TableBestResponse ok")


def test_negotiation():
    game = NegotiationGTBenchGame(n_rounds=4)
    for opp in check_disjoint(game):
        rng = np.random.default_rng(1)
        state = game.reset(opp, rng)
        pool = state["pool"]
        done = False
        while not done:
            demand = [int(rng.integers(0, pool[i] + 1)) for i in range(N_ITEMS)]
            state, _, _, done = game.step(demand, state, rng)
            opp_demand = state["h_opp"][-1]
            assert len(opp_demand) == N_ITEMS
            assert all(0 <= opp_demand[i] <= pool[i] for i in range(N_ITEMS)), (
                opp.name, opp_demand, pool)
    print("negotiation_gt held-out ok")


def test_auction():
    game = AuctionGame(n_rounds=6)
    for opp in check_disjoint(game):
        state = play_episode(game, opp, lambda s, rng: int(rng.integers(1, 4)))
        assert all(b in (1, 2, 3) for b in state["h_opp"]), (opp.name, state["h_opp"])
    print("auction held-out ok")


if __name__ == "__main__":
    test_ipd()
    test_kuhn()
    test_negotiation()
    test_auction()
    print("test_heldout: all ok")
