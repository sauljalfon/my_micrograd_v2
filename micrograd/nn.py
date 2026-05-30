from .engine import Value
import random


class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []


class Neuron(Module):
    def __init__(self, nin: int, activation: str = "relu"):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        self.activation = activation

    def __call__(self, x):
        # w * x + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "relu":
            out = act.relu()
        elif self.activation == "sigmoid":
            out = act.sigmoid()
        elif self.activation == "tanh":
            out = act.tanh()
        elif self.activation == "linear":
            out = act
        else:
            raise ValueError("Unknown activation function")

        return out

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, nin: int, nout: int, activation="relu"):
        self.neurons = [Neuron(nin, activation) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neurons in self.neurons for p in neurons.parameters()]


class MLP(Module):
    def __init__(
        self, nin: int, nouts: list, hidden_activation: str, output_activation: str
    ) -> None:
        sz = [nin] + nouts

        self.layers = []
        for i in range(len(nouts)):
            if i == len(nouts) - 1:
                self.layers.append(Layer(sz[i], sz[i + 1], output_activation))
            else:
                self.layers.append(Layer(sz[i], sz[i + 1], hidden_activation))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
