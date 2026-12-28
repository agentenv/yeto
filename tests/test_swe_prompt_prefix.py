"""Long native SWE replies must preserve per-token training data without a copy per prompt."""
from dataclasses import replace

import pytest

from yeto.rl.agentic.tokens import join_turns
from yeto.rl.agentic.types import PromptPrefix, TokenAlignmentError, TokenTurn
from yeto.rl.harness.gateway.recorder import _sample_turns


def test_long_session_uses_one_prefix_backing_store():
    n = 512
    width = 512
    ids = tuple(range(n * width))
    mask = [0] * len(ids)
    turns = []
    for i in range(n):
        end = (i + 1) * width
        mask[end - 2:end] = [1, 1]
        turns.append(dict(turn=i, prompt_added=ids[end-width:end-2], completion=ids[end-2:end],
                          logprobs=(-0.125, -0.25), weight_version_spans=((0, 2, i // 64),)))
    sample = dict(segment=0, token_ids=ids, loss_mask=mask, turns=turns)
    calls = _sample_turns(sample, share_prefixes=True)
    assert all(t.prompt_ids.source is ids for t in calls)
    seg = join_turns(calls, max_response_len=262144)
    assert not seg.truncated and seg.prompt_ids + seg.response_ids == ids
    assert list(seg.response_mask) == mask[width - 2:]
    assert seg.weight_version_calls[-1] == ((262142, 262144, 7),)
    assert sum(seg.response_mask) == 1024 and len(seg.response_ids) > 65536


def test_prefix_views_refuse_changed_history_and_preserve_rebase():
    source = (1, 2, 3, 4, 5)
    a = TokenTurn(PromptPrefix(source, 2), (7,), (-0.1,))
    b = TokenTurn(PromptPrefix(source, 4), (5,), (-0.1,))
    with pytest.raises(TokenAlignmentError, match="history rewritten"):
        join_turns([a, b])
    result = join_turns([a, b], rebase=True)
    assert result.rebased_turns == 1 and result.rebase_dropped_tokens == 1
    assert result.response_mask == (0, 0, 1)
    exact = replace(a, completion_ids=(3,))
    ref = join_turns([replace(exact, prompt_ids=source[:2]), replace(b, prompt_ids=source[:4])])
    assert join_turns([exact, b]) == ref
    other = replace(b, prompt_ids=PromptPrefix((1, 0, 3, 4, 5), 4))
    with pytest.raises(TokenAlignmentError, match="history rewritten"):
        join_turns([exact, other], rebase=True)


def test_prefix_cannot_read_future_tokens():
    ids = tuple(range(10))
    view = PromptPrefix(ids, 3)
    assert list(view) == [0, 1, 2] and view[-1] == 2
    assert view[1:100] == (1, 2) and view[::-1] == (2, 1, 0)
    with pytest.raises(IndexError):
        _ = view[3]
    with pytest.raises(IndexError):
        _ = view[-4]
    with pytest.raises(ValueError):
        PromptPrefix(ids, 11)
