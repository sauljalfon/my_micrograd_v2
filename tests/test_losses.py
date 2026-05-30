import math
import pytest

from micrograd.engine import Value
from micrograd.losses import (
    mse_loss,
    binary_cross_entropy_loss,
    softmax,
    softmax_multi_cross_entropy_loss,
)


def approx(x, y, epsilon=1e-6):
    return abs(x - y) < epsilon


def test_mse_zero_when_prediction_equals_target():
    pred = [Value(2.0)]
    target = [Value(2.0)]

    loss = mse_loss(pred, target)

    assert approx(loss.data, 0.0)


def test_mse_single_wrong_prediction():
    pred = [Value(3.0)]
    target = [5.0]

    loss = mse_loss(pred, target)

    assert approx(loss.data, 4.0)


def test_mse_multiple_predictions_mean():
    pred = [Value(1.0), Value(3.0)]
    target = [1.0, 5.0]

    loss = mse_loss(pred, target)

    assert approx(loss.data, 2.0)


def test_mse_backward_gradient_direction():
    pred = Value(3.0)
    target = 5.0

    loss = mse_loss([pred], [target])
    loss.backward()

    assert approx(pred.grad, -4.0)


def test_bce_target_one_good_prediction_lower_than_bad():
    good = binary_cross_entropy_loss([Value(0.9)], [1])
    bad = binary_cross_entropy_loss([Value(0.1)], [1])

    assert good.data < bad.data


def test_bce_target_zero_good_prediction_lower_than_bad():
    good = binary_cross_entropy_loss([Value(0.1)], [0])
    bad = binary_cross_entropy_loss([Value(0.9)], [0])

    assert good.data < bad.data


def test_bce_returns_value():
    loss = binary_cross_entropy_loss([Value(0.8)], [1])

    assert isinstance(loss, Value)


def test_bce_target_one_gradient_is_negative():
    pred = Value(0.9)

    loss = binary_cross_entropy_loss([pred], [1])
    loss.backward()

    assert pred.grad < 0


def test_bce_target_zero_gradient_is_positive():
    pred = Value(0.1)

    loss = binary_cross_entropy_loss([pred], [0])
    loss.backward()

    assert pred.grad > 0


def test_softmax_returns_same_length():
    logits = [Value(1.0), Value(2.0), Value(3.0)]

    probs = softmax(logits)

    assert len(probs) == 3


def test_softmax_probabilities_sum_to_one():
    logits = [Value(1.0), Value(2.0), Value(3.0)]

    probs = softmax(logits)
    total = sum(p.data for p in probs)

    assert approx(total, 1.0)


def test_softmax_equal_logits_give_equal_probs():
    logits = [Value(0.0), Value(0.0), Value(0.0)]

    probs = softmax(logits)

    assert approx(probs[0].data, 1 / 3)
    assert approx(probs[1].data, 1 / 3)
    assert approx(probs[2].data, 1 / 3)


def test_softmax_highest_logit_highest_probability():
    logits = [Value(1.0), Value(5.0), Value(2.0)]

    probs = softmax(logits)

    assert probs[1].data > probs[0].data
    assert probs[1].data > probs[2].data


def test_softmax_cross_entropy_good_logits_lower_than_bad():
    good_logits = [Value(5.0), Value(0.0), Value(0.0)]
    bad_logits = [Value(0.0), Value(5.0), Value(0.0)]

    good_loss = softmax_multi_cross_entropy_loss(good_logits, target_index=0)
    bad_loss = softmax_multi_cross_entropy_loss(bad_logits, target_index=0)

    assert good_loss.data < bad_loss.data


def test_softmax_cross_entropy_returns_value():
    logits = [Value(2.0), Value(1.0), Value(0.0)]

    loss = softmax_multi_cross_entropy_loss(logits, target_index=0)

    assert isinstance(loss, Value)


def test_softmax_cross_entropy_backward_reaches_logits():
    logits = [Value(2.0), Value(1.0), Value(0.0)]

    loss = softmax_multi_cross_entropy_loss(logits, target_index=0)
    loss.backward()

    assert any(logit.grad != 0 for logit in logits)


def test_softmax_cross_entropy_correct_class_gradient_negative():
    logits = [Value(2.0), Value(1.0), Value(0.0)]

    loss = softmax_multi_cross_entropy_loss(logits, target_index=0)
    loss.backward()

    assert logits[0].grad < 0


def test_softmax_cross_entropy_wrong_class_gradients_positive():
    logits = [Value(2.0), Value(1.0), Value(0.0)]

    loss = softmax_multi_cross_entropy_loss(logits, target_index=0)
    loss.backward()

    assert logits[1].grad > 0
    assert logits[2].grad > 0
