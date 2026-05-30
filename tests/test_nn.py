from micrograd.nn import *


def test_neuron_parameters():
    neuron = Neuron(nin=3)
    assert len(neuron.parameters()) == 4


def test_layer_parameters():
    layer = Layer(nin=3, nout=3)
    assert len(layer.parameters()) == 12


def test_mlp_parameters():
    mlp = MLP(
        nin=3, nouts=[3, 3, 1], hidden_activation="relu", output_activation="sigmoid"
    )
    assert len(mlp.parameters()) == 28


def test_neuron_relu():
    n = Neuron(nin=2, activation="relu")
    n.w = [Value(1.0), Value(1.0)]
    n.b = Value(0.0)
    out = n([2.0, 3.0])
    assert out.data == 5.0


def test_neuron_negative():
    n = Neuron(nin=2, activation="relu")
    n.w = [Value(1.0), Value(1.0)]
    n.b = Value(0.0)
    out = n([-2.0, -3.0])
    assert out.data == 0.0


def test_neuron_sigmoid():
    n = Neuron(nin=1, activation="sigmoid")
    n.w = [Value(1.0)]
    n.b = Value(0.0)
    out = n([0.0])
    assert out.data == 0.5


def test_neuron_tanh():
    n = Neuron(nin=1, activation="tanh")
    n.w = [Value(1.0)]
    n.b = Value(0.0)
    out = n([0.0])
    assert out.data == 0.0


def test_neuron_linear():
    n = Neuron(nin=2, activation="linear")
    n.w = [Value(2.0), Value(3.0)]
    n.b = Value(1.0)
    out = n([4.0, 5.0])
    assert out.data == 2 * 4 + 3 * 5 + 1


def test_layer_single_neuron_returns_value():
    layer = Layer(nin=2, nout=1, activation="linear")
    out = layer([1.0, 2.0])
    assert isinstance(out, Value)


def test_layer_single_neuron_returns_list():
    layer = Layer(nin=2, nout=3, activation="linear")
    out = layer([1.0, 2.0])
    assert isinstance(out, list)
    assert len(out) == 3
    all(isinstance(o, Value) for o in out)


def test_mlp_forward():
    mlp = MLP(
        nin=3, nouts=[4, 4, 1], hidden_activation="relu", output_activation="sigmoid"
    )
    out = mlp([1.0, 2.0, 3.0])
    assert isinstance(out, Value)


def test_mlp_forward_matches_layer_shapes():
    mlp = MLP(nin=4, nouts=[3, 2], hidden_activation="relu", output_activation="linear")
    out = mlp([1.0, 2.0, 3.0, 4.0])
    assert isinstance(out, list)
    assert len(out) == 2


def test_neuron_backward():
    n = Neuron(nin=2, activation="linear")
    n.w = [Value(1.0), Value(1.0)]
    n.b = Value(0.0)
    out = n([2.0, 3.0])
    out.backward()
    assert n.w[0].grad == 2.0
    assert n.w[1].grad == 3.0
    assert n.b.grad == 1.0


def test_mlp_gradient_flow():
    mlp = MLP(nin=2, nouts=[2, 1], hidden_activation="relu", output_activation="linear")
    out = mlp([1.0, 2.0])
    out.backward()
    for p in mlp.parameters():
        assert p.grad is not None


def test_zero_grad():
    mlp = MLP(nin=2, nouts=[2, 1], hidden_activation="relu", output_activation="linear")
    out = mlp([1.0, 2.0])
    out.backward()
    mlp.zero_grad()
    for p in mlp.parameters():
        assert p.grad == 0
