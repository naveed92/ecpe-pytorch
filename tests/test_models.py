import numpy as np
import pytest
import torch

from ecpe.models import (
    E2E,
    DqanPairClassifier,
    EcpePairClassifier,
    HBiLstmClassifier,
    IndependentMultitaskClassifier,
    InteractiveMultitaskClassifier,
)
from ecpe.models.components import LstmSentEncoder, WordAttention

VOCAB, DIM, HIDDEN = 30, 8, 6


@pytest.fixture
def emb_matrix():
    matrix = np.random.default_rng(0).normal(size=(VOCAB, DIM)).astype(np.float32)
    matrix[0] = 0
    return matrix


def doc_batch(batch_size=3, max_doc_len=5, max_sent_len=7, seed=0):
    """Random documents with realistic padding: word id 0 and length 0 beyond each document."""
    g = torch.Generator().manual_seed(seed)
    doc_lens = torch.randint(1, max_doc_len + 1, (batch_size,), generator=g)
    doc_lens[0] = max_doc_len
    sent_lens = torch.randint(1, max_sent_len + 1, (batch_size, max_doc_len), generator=g)
    x = torch.randint(1, VOCAB, (batch_size, max_doc_len, max_sent_len), generator=g)
    for b in range(batch_size):
        sent_lens[b, doc_lens[b] :] = 0
        for d in range(max_doc_len):
            x[b, d, sent_lens[b, d] :] = 0
    return x, sent_lens, doc_lens


def e2e_distance(doc_lens, max_doc_len):
    idx = torch.arange(max_doc_len)
    relative = (idx[None, :] - idx[:, None]).clamp(-10, 10) + 100
    distance = torch.zeros(len(doc_lens), max_doc_len, max_doc_len, dtype=torch.long)
    for b, n in enumerate(doc_lens.tolist()):
        distance[b, :n, :n] = relative[:n, :n]
    return distance


def clause_models(emb_matrix):
    return {
        "single": HBiLstmClassifier(emb_matrix, HIDDEN, HIDDEN),
        "indep": IndependentMultitaskClassifier(emb_matrix, HIDDEN, HIDDEN),
        "inter-ec": InteractiveMultitaskClassifier(emb_matrix, HIDDEN, HIDDEN, first="emotion"),
        "inter-ce": InteractiveMultitaskClassifier(emb_matrix, HIDDEN, HIDDEN, first="cause"),
    }


@pytest.mark.parametrize("name", ["single", "indep", "inter-ec", "inter-ce"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_clause_model_output_shapes(emb_matrix, name, batch_size):
    model = clause_models(emb_matrix)[name]
    x, sent_lens, doc_lens = doc_batch(batch_size)
    outputs = model(x, sent_lens, doc_lens)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)

    assert len(outputs) == (1 if name == "single" else 2)
    assert all(out.shape == (batch_size, 5, 2) for out in outputs)


def test_interactive_model_feeds_the_first_task_into_the_second(emb_matrix):
    x, sent_lens, doc_lens = doc_batch()
    for first, dependent in (("emotion", 1), ("cause", 0)):
        model = InteractiveMultitaskClassifier(emb_matrix, HIDDEN, HIDDEN, first=first)
        outputs = model(x, sent_lens, doc_lens)
        grads = torch.autograd.grad(outputs[dependent].sum(), model.first_encoder.pred_layer.weight)
        assert grads[0].abs().sum() > 0


@pytest.mark.parametrize("batch_size", [1, 4])
def test_ecpe_pair_classifier(emb_matrix, batch_size):
    model = EcpePairClassifier(emb_matrix, HIDDEN, embedding_dim_pos=4)
    x = torch.randint(1, VOCAB, (batch_size, 2, 7))
    sent_lens = torch.full((batch_size, 2), 7)
    distance = torch.randint(90, 110, (batch_size,))
    assert model(x, sent_lens, distance).shape == (batch_size, 2)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_dqan_pair_classifier(emb_matrix, batch_size):
    model = DqanPairClassifier(emb_matrix, n_hidden=8, n_head=2, embedding_dim_pos=4).eval()
    x, sent_lens, doc_lens = doc_batch(batch_size)
    pair = torch.zeros(batch_size, 2, dtype=torch.long)
    dis = torch.arange(5).expand(batch_size, 5) + 100
    assert model(x, sent_lens, doc_lens, pair, dis, dis).shape == (batch_size, 2)


def test_dqan_rejects_dimensions_the_attention_cannot_split(emb_matrix):
    with pytest.raises(ValueError, match="divisible"):
        DqanPairClassifier(emb_matrix, n_hidden=9, n_head=4, embedding_dim_pos=4)


@pytest.mark.parametrize("first", ["emotion", "cause"])
def test_e2e_output_shapes(emb_matrix, first):
    model = E2E(emb_matrix, n_hidden=HIDDEN, embedding_dim_pos=4, first=first)
    x, sent_lens, doc_lens = doc_batch()
    logits_emotion, logits_cause, logits_pair = model(x, sent_lens, doc_lens, e2e_distance(doc_lens, 5))

    assert logits_emotion.shape == logits_cause.shape == (3, 5, 2)
    assert logits_pair.shape == (3, 5, 5, 2)


@pytest.mark.parametrize("first, clause", [("emotion", 3), ("cause", 1)])
def test_e2e_pair_grid_is_emotion_by_cause(emb_matrix, first, clause):
    """logits_pair[b, i, j] reads the emotion state of clause i and the cause state of clause j.

    The state of the task predicted second feeds nothing but the pair scorer, so the
    score of pair (1, 3) must depend on exactly one of its rows: clause 3 when the
    second task is cause extraction, clause 1 when it is emotion extraction.
    """
    model = E2E(emb_matrix, n_hidden=32, embedding_dim_pos=4, first=first).eval()
    x, sent_lens, doc_lens = doc_batch(batch_size=1)
    captured = {}
    model.second_encoder.lstm.register_forward_hook(lambda m, i, out: captured.update(state=out[0].data))

    _, _, logits_pair = model(x, sent_lens, doc_lens, e2e_distance(doc_lens, 5))
    (grad,) = torch.autograd.grad(logits_pair[0, 1, 3].sum(), captured["state"])
    # PackedSequence data is time-major: with a single document, row t is clause t.
    assert grad.abs().sum(1).nonzero().flatten().tolist() == [clause]


def test_dropout_is_off_in_eval_mode(emb_matrix):
    """Regression test: dropout used to stay active during evaluation."""
    x, sent_lens, doc_lens = doc_batch()
    model = InteractiveMultitaskClassifier(emb_matrix, HIDDEN, HIDDEN, p_dropout=0.5, p_dropout_out=0.5)

    model.eval()
    first, second = model(x, sent_lens, doc_lens), model(x, sent_lens, doc_lens)
    assert all(torch.equal(a, b) for a, b in zip(first, second))

    model.train()
    first, second = model(x, sent_lens, doc_lens), model(x, sent_lens, doc_lens)
    assert not torch.equal(first[0], second[0])


def test_models_do_not_modify_their_inputs(emb_matrix):
    """Regression test: clause lengths of 0 used to be overwritten with 1 in place."""
    x, sent_lens, doc_lens = doc_batch()
    expected = sent_lens.clone()
    HBiLstmClassifier(emb_matrix, HIDDEN, HIDDEN)(x, sent_lens, doc_lens)
    pair = torch.zeros(3, 2, dtype=torch.long)
    dis = torch.arange(5).expand(3, 5) + 100
    DqanPairClassifier(emb_matrix, 8, 2, 4).eval()(x, sent_lens, doc_lens, pair, dis, dis)
    assert torch.equal(sent_lens, expected)


def test_padding_does_not_change_the_predictions(emb_matrix):
    model = E2E(emb_matrix, n_hidden=HIDDEN, embedding_dim_pos=4).eval()
    x, sent_lens, doc_lens = doc_batch(max_doc_len=5, max_sent_len=7)
    out = model(x, sent_lens, doc_lens, e2e_distance(doc_lens, 5))

    # Pad the same batch to 8 clauses of 10 tokens.
    x_padded = torch.zeros(3, 8, 10, dtype=torch.long)
    x_padded[:, :5, :7] = x
    lens_padded = torch.zeros(3, 8, dtype=torch.long)
    lens_padded[:, :5] = sent_lens
    out_padded = model(x_padded, lens_padded, doc_lens, e2e_distance(doc_lens, 8))

    for b, n in enumerate(doc_lens.tolist()):
        assert torch.allclose(out[0][b, :n], out_padded[0][b, :n], atol=1e-5)
        assert torch.allclose(out[1][b, :n], out_padded[1][b, :n], atol=1e-5)
        assert torch.allclose(out[2][b, :n, :n], out_padded[2][b, :n, :n], atol=1e-5)


def test_sentence_encoder_gives_padded_clauses_a_zero_vector(emb_matrix):
    encoder = LstmSentEncoder(emb_matrix, HIDDEN).eval()
    x, sent_lens, doc_lens = doc_batch()
    out = encoder(x, sent_lens)

    assert out.shape == (3, 5, 2 * HIDDEN)
    assert torch.all(out[sent_lens == 0] == 0)
    assert torch.all(out[sent_lens > 0].abs().sum(-1) > 0)


def test_word_attention_ignores_padded_tokens():
    attention = WordAttention(4)
    h = torch.randn(2, 5, 4)
    mask = torch.tensor([[True, True, False, False, False], [True] * 5])
    changed = h.clone()
    changed[0, 2:] = 100.0
    assert torch.allclose(attention(h, mask)[0], attention(changed, mask)[0])


def test_word_embedding_is_initialised_from_the_matrix_and_frozen_by_default(emb_matrix):
    encoder = LstmSentEncoder(emb_matrix, HIDDEN)
    assert torch.equal(encoder.embedding.weight, torch.from_numpy(emb_matrix))
    assert not encoder.embedding.weight.requires_grad
    assert LstmSentEncoder(emb_matrix, HIDDEN, freeze_embeddings=False).embedding.weight.requires_grad
