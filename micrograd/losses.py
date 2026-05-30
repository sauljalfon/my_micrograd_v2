from .engine import *


def mse_loss(y_pred: list, y_true: list):
    return sum((yout - ygt) ** 2 for yout, ygt in zip(y_pred, y_true)) / len(y_true)


def binary_cross_entropy_loss(y_pred: list, y_true: list):
    return -sum(
        y_gt * y_out.log() + (1 - y_gt) * (Value(1) - y_out).log()
        for y_out, y_gt in zip(y_pred, y_true)
    ) / len(y_true)


def softmax(logits: list):
    exps = [logits[i].exp() for i in range(len(logits))]
    sum_exps = sum(exps)
    probs = [exps[i] / sum_exps for i in range(len(logits))]
    return probs


def softmax_multi_cross_entropy_loss(logits: list, target_index: int):
    probs = softmax(logits)
    loss = -probs[target_index].log()
    return loss
