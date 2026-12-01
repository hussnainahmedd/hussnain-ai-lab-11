"""Task 2: backpropagation for XOR, verified with a numeric gradient check."""

import math
import random

XOR_DATA = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]


def sigmoid(t):
    # Return the sigmoid of t without overflowing for extreme inputs.
    if t >= 0:
        return 1 / (1 + math.exp(-t))
    exp_t = math.exp(t)
    return exp_t / (1 + exp_t)


def new_network(inputs, hidden, seed):
    # Create a network with small reproducible random weights and zero biases.
    rng = random.Random(seed)
    return {
        "w_hidden": [[rng.uniform(-0.5, 0.5) for _ in range(inputs)] for _ in range(hidden)],
        "b_hidden": [0.0 for _ in range(hidden)],
        "w_out": [rng.uniform(-0.5, 0.5) for _ in range(hidden)],
        "b_out": 0.0,
    }


def forward(net, inputs):
    # Run one forward pass and return the hidden outputs and final output.
    hidden_out = []
    for j, weights in enumerate(net["w_hidden"]):
        total = net["b_hidden"][j]
        for value, weight in zip(inputs, weights):
            total += value * weight
        hidden_out.append(sigmoid(total))

    output_total = net["b_out"]
    for value, weight in zip(hidden_out, net["w_out"]):
        output_total += value * weight
    return hidden_out, sigmoid(output_total)


def loss(net, data):
    # Return the mean squared error over the whole dataset.
    total = 0.0
    for inputs, target in data:
        _, output = forward(net, inputs)
        total += (output - target) ** 2
    return total / len(data)


def parameter_locations(net):
    # List every trainable parameter with a readable name and its location.
    locations = []
    for j, row in enumerate(net["w_hidden"]):
        for i in range(len(row)):
            locations.append((f"w_hidden[{j}][{i}]", ("w_hidden", j, i)))
    for j in range(len(net["b_hidden"])):
        locations.append((f"b_hidden[{j}]", ("b_hidden", j)))
    for j in range(len(net["w_out"])):
        locations.append((f"w_out[{j}]", ("w_out", j)))
    locations.append(("b_out", ("b_out",)))
    return locations


def get_parameter(net, where):
    # Read the parameter identified by a location tuple.
    if where[0] == "w_hidden":
        return net["w_hidden"][where[1]][where[2]]
    if where[0] == "b_hidden":
        return net["b_hidden"][where[1]]
    if where[0] == "w_out":
        return net["w_out"][where[1]]
    return net["b_out"]


def set_parameter(net, where, value):
    # Write a value to the parameter identified by a location tuple.
    if where[0] == "w_hidden":
        net["w_hidden"][where[1]][where[2]] = value
    elif where[0] == "b_hidden":
        net["b_hidden"][where[1]] = value
    elif where[0] == "w_out":
        net["w_out"][where[1]] = value
    else:
        net["b_out"] = value


def numeric_slope(net, data, where, nudge=0.00001):
    # Estimate one slope by nudging the parameter both ways and restoring it.
    original = get_parameter(net, where)
    set_parameter(net, where, original + nudge)
    loss_up = loss(net, data)
    set_parameter(net, where, original - nudge)
    loss_down = loss(net, data)
    set_parameter(net, where, original)
    return (loss_up - loss_down) / (2 * nudge)


def gradient_with_factor(net, data, output_factor):
    # Accumulate backpropagation gradients using the given output factor.
    grad_w_hidden = [[0.0 for _ in row] for row in net["w_hidden"]]
    grad_b_hidden = [0.0 for _ in net["b_hidden"]]
    grad_w_out = [0.0 for _ in net["w_out"]]
    grad_b_out = 0.0

    for inputs, target in data:
        hidden_out, output = forward(net, inputs)
        delta_out = output_factor * (output - target) * output * (1 - output)
        grad_b_out += delta_out

        for j in range(len(hidden_out)):
            grad_w_out[j] += delta_out * hidden_out[j]
            share = delta_out * net["w_out"][j]
            delta_hidden = share * hidden_out[j] * (1 - hidden_out[j])
            grad_b_hidden[j] += delta_hidden
            for i, value in enumerate(inputs):
                grad_w_hidden[j][i] += delta_hidden * value

    count = len(data)
    return {
        "w_hidden": [[value / count for value in row] for row in grad_w_hidden],
        "b_hidden": [value / count for value in grad_b_hidden],
        "w_out": [value / count for value in grad_w_out],
        "b_out": grad_b_out / count,
    }


def backprop_gradient(net, data):
    # Return the correct average backpropagation gradient for every parameter.
    return gradient_with_factor(net, data, output_factor=2)


def gradient_value(gradient, where):
    # Read one gradient value using the same location format as the network.
    if where[0] == "w_hidden":
        return gradient["w_hidden"][where[1]][where[2]]
    if where[0] == "b_hidden":
        return gradient["b_hidden"][where[1]]
    if where[0] == "w_out":
        return gradient["w_out"][where[1]]
    return gradient["b_out"]


def gradient_check(net, data, output_factor=2, print_table=True):
    # Compare numeric and backprop slopes and return the largest disagreement.
    gradient = gradient_with_factor(net, data, output_factor)
    largest = 0.0
    if print_table:
        print("weight           numeric        backprop      difference")
    for name, where in parameter_locations(net):
        numeric = numeric_slope(net, data, where)
        backprop = gradient_value(gradient, where)
        difference = abs(numeric - backprop)
        largest = max(largest, difference)
        if print_table:
            print(f"{name:<16} {numeric:>10.6f} {backprop:>13.6f} {difference:>16.12f}")
    return largest


def correct_count(net, data):
    # Count examples classified correctly using 0.5 as the decision boundary.
    count = 0
    for inputs, target in data:
        _, output = forward(net, inputs)
        prediction = 1 if output >= 0.5 else 0
        if prediction == target:
            count += 1
    return count


def apply_gradient(net, gradient, rate):
    # Move every parameter one gradient-descent step downhill.
    for j, row in enumerate(net["w_hidden"]):
        for i in range(len(row)):
            net["w_hidden"][j][i] -= rate * gradient["w_hidden"][j][i]
    for j in range(len(net["b_hidden"])):
        net["b_hidden"][j] -= rate * gradient["b_hidden"][j]
        net["w_out"][j] -= rate * gradient["w_out"][j]
    net["b_out"] -= rate * gradient["b_out"]


def train(net, data, rate, steps, output_factor=2, show_progress=True):
    # Train with full-batch gradient descent and print loss at checkpoints.
    checkpoints = {0, 500, 1000, 1500, 2000, 2500, steps}
    for step in range(steps + 1):
        if show_progress and step in checkpoints:
            print(f"step {step:<5} loss {loss(net, data):.6f}   correct {correct_count(net, data)}/4")
        if step == steps:
            break
        gradient = gradient_with_factor(net, data, output_factor)
        apply_gradient(net, gradient, rate)
    return loss(net, data)


def traced_example(net):
    # Print one forward and backward pass for the input (0, 1).
    inputs, target = (0, 1), 1
    hidden_out, output = forward(net, inputs)
    delta_out = 2 * (output - target) * output * (1 - output)
    hidden_deltas = []
    for j in range(len(hidden_out)):
        share = delta_out * net["w_out"][j]
        hidden_deltas.append(share * hidden_out[j] * (1 - hidden_out[j]))

    print("input (0, 1), target 1")
    print(
        "forward  : hidden ["
        + ", ".join(f"{value:.4f}" for value in hidden_out)
        + f"]  output {output:.4f}"
    )
    print(f"backward : delta_out {delta_out:.4f}")
    print(f"hidden 1 delta {hidden_deltas[0]:.4f}   hidden 2 delta {hidden_deltas[1]:.4f}")


def main():
    # Run the derivative table, trace, gradient check and XOR training.
    print("THE SIGMOID DERIVATIVE")
    print("s        s*(1-s)")
    for s in (0.10, 0.30, 0.50, 0.70, 0.90):
        note = "      most responsive" if s == 0.50 else ""
        print(f"{s:.2f}     {s * (1 - s):.4f}{note}")

    net = new_network(inputs=2, hidden=2, seed=2)
    print("\nONE EXAMPLE, TRACED BY HAND")
    traced_example(net)

    print("\nGRADIENT CHECK")
    largest = gradient_check(net, XOR_DATA)
    print(f"largest disagreement : {largest:.12f}")

    print("\nTRAINING XOR")
    train(net, XOR_DATA, rate=1.0, steps=3000)
    if correct_count(net, XOR_DATA) == 4:
        print("final: all four correct")

    broken_net = new_network(inputs=2, hidden=2, seed=2)
    broken_largest = gradient_check(
        broken_net, XOR_DATA, output_factor=3, print_table=False
    )
    broken_loss = train(
        broken_net,
        XOR_DATA,
        rate=1.0,
        steps=3000,
        output_factor=3,
        show_progress=False,
    )
    print("\nBROKEN GRADIENT TEST (factor 3 instead of 2)")
    print(f"largest disagreement : {broken_largest:.12f}")
    print(
        f"after training: loss {broken_loss:.6f}   "
        f"correct {correct_count(broken_net, XOR_DATA)}/4"
    )


if __name__ == "__main__":
    main()
