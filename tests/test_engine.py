import pytest
from micrograd.engine import Value


def test_add_forward():
    a = Value(2.0)
    b = Value(3.0)

    c = a + b
    assert c.data == 5.0


def test_mul_forward():
    a = Value(2.0)
    b = Value(3.0)

    c = a * b
    assert c.data == 6.0


def test_add_backward():
    a = Value(2.0)
    b = Value(3.0)

    c = a + b
    c.backward()

    assert a.grad == 1.0
    assert b.grad == 1.0


def test_mul_backward():
    a = Value(2.0)
    b = Value(3.0)

    c = a * b
    c.backward()

    assert a.grad == 3.0
    assert b.grad == 2.0


def tanh_forward():
    a = Value(2.0)
    b = a.tanh()
    assert b.data == 0.9640275800758169


def tanh_backward():
    a = Value(2.0)
    b = a.tanh()
    b.backward()
    assert a.grad == 1.0
