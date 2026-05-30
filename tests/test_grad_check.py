import math
from micrograd.engine import Value


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


def numerical_grad(f, inputs, index, h=1e-5):
    """
    f: function that takes a list of inputs and returns a single value
    inputs: list of inputs
    index: index of the input to take the gradient with respect to
    """

    inputs_plus = inputs[:]
    inputs_minus = inputs[:]

    inputs_plus[index] += h
    inputs_minus[index] -= h

    return (f(inputs_plus) - f(inputs_minus)) / (2 * h)


def test_mul_gradient_check():
    def f(xs):
        x, y = xs
        return (Value(x) * Value(y)).data

    x = Value(3.0)
    y = Value(4.0)

    out = x * y
    out.backward()

    inputs = [x.data, y.data]

    assert close(x.grad, numerical_grad(f, inputs, 0))
    assert close(y.grad, numerical_grad(f, inputs, 1))


def test_add_gradient_check():
    def f(xs):
        x, y = xs
        return (Value(x) + Value(y)).data

    x = Value(3.0)
    y = Value(4.0)

    out = x + y
    out.backward()

    inputs = [3.0, 4.0]

    assert close(x.grad, numerical_grad(f, inputs, 0))
    assert close(y.grad, numerical_grad(f, inputs, 1))


def test_compound_expression_gradient_check():
    def f(xs):
        a, b, c = xs
        return ((Value(a) * Value(b)) + Value(c)).data

    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)

    out = a * b + c
    out.backward()

    inputs = [2.0, -3.0, 10.0]

    assert close(a.grad, numerical_grad(f, inputs, 0))
    assert close(b.grad, numerical_grad(f, inputs, 1))
    assert close(c.grad, numerical_grad(f, inputs, 2))


def test_reused_variable_gradient_check():
    def f(xs):
        x = Value(xs[0])
        return (x + x).data

    x = Value(3.0)

    out = x + x
    out.backward()

    inputs = [3.0]

    assert close(x.grad, numerical_grad(f, inputs, 0))


def test_deeper_expression_gradient_check():
    def f(xs):
        a, b, c, d = xs
        a = Value(a)
        b = Value(b)
        c = Value(c)
        d = Value(d)

        out = (a * b + c) * d
        return out.data

    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = Value(-2.0)

    out = (a * b + c) * d
    out.backward()

    inputs = [2.0, -3.0, 10.0, -2.0]

    assert close(a.grad, numerical_grad(f, inputs, 0))
    assert close(b.grad, numerical_grad(f, inputs, 1))
    assert close(c.grad, numerical_grad(f, inputs, 2))
    assert close(d.grad, numerical_grad(f, inputs, 3))
