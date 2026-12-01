"""Task 3: train and tune a small network on roll-number-generated data."""

import math
import random

ROLL_NUMBER = 242816
STUDY_CUT = 10.0
ATTEND_CUT = 60.0
TRAIN_STEPS = 2000


def build_dataset():
    # Generate the 200 records exactly from the roll-number rule in the task.
    rng = random.Random(ROLL_NUMBER)
    threshold = 0.25 + (ROLL_NUMBER % 5) * 0.03
    data = []
    for _ in range(200):
        study = round(rng.uniform(0, 20), 1)
        attend = round(rng.uniform(0, 100), 1)
        label = 1 if (study / 20) * (attend / 100) > threshold else 0
        data.append(((study, attend), label))
    return data, threshold


def scale(data):
    # Scale study and attendance into the 0-to-1 range.
    return [((study / 20, attend / 100), label) for (study, attend), label in data]


def split(data, fraction):
    # Split the data into a training part and a held-out part.
    cut = int(len(data) * fraction)
    return data[:cut], data[cut:]


def sigmoid(t):
    # Return the sigmoid of t without overflowing for extreme inputs.
    if t >= 0:
        return 1 / (1 + math.exp(-t))
    exp_t = math.exp(t)
    return exp_t / (1 + exp_t)


def new_network(hidden, seed):
    # Create a two-input network with small reproducible random weights.
    rng = random.Random(seed)
    return {
        "w_hidden": [[rng.uniform(-0.5, 0.5) for _ in range(2)] for _ in range(hidden)],
        "b_hidden": [0.0 for _ in range(hidden)],
        "w_out": [rng.uniform(-0.5, 0.5) for _ in range(hidden)],
        "b_out": 0.0,
    }


def zero_network(hidden):
    # Create a network whose every weight and bias starts at exactly zero.
    return {
        "w_hidden": [[0.0, 0.0] for _ in range(hidden)],
        "b_hidden": [0.0 for _ in range(hidden)],
        "w_out": [0.0 for _ in range(hidden)],
        "b_out": 0.0,
    }


def forward(net, inputs):
    # Run one forward pass and return the hidden outputs and final output.
    hidden_out = []
    for j, weights in enumerate(net["w_hidden"]):
        total = net["b_hidden"][j] + inputs[0] * weights[0] + inputs[1] * weights[1]
        hidden_out.append(sigmoid(total))

    output_total = net["b_out"]
    for value, weight in zip(hidden_out, net["w_out"]):
        output_total += value * weight
    return hidden_out, sigmoid(output_total)


def loss(net, data):
    # Return the mean squared error over the supplied dataset.
    total = 0.0
    for inputs, target in data:
        _, output = forward(net, inputs)
        total += (output - target) ** 2
    return total / len(data)


def gradient(net, data):
    # Compute the average backpropagation gradient over the supplied dataset.
    grad_w_hidden = [[0.0, 0.0] for _ in net["w_hidden"]]
    grad_b_hidden = [0.0 for _ in net["b_hidden"]]
    grad_w_out = [0.0 for _ in net["w_out"]]
    grad_b_out = 0.0

    for inputs, target in data:
        hidden_out, output = forward(net, inputs)
        delta_out = 2 * (output - target) * output * (1 - output)
        grad_b_out += delta_out
        for j in range(len(hidden_out)):
            grad_w_out[j] += delta_out * hidden_out[j]
            share = delta_out * net["w_out"][j]
            delta_hidden = share * hidden_out[j] * (1 - hidden_out[j])
            grad_b_hidden[j] += delta_hidden
            grad_w_hidden[j][0] += delta_hidden * inputs[0]
            grad_w_hidden[j][1] += delta_hidden * inputs[1]

    count = len(data)
    return {
        "w_hidden": [[value / count for value in row] for row in grad_w_hidden],
        "b_hidden": [value / count for value in grad_b_hidden],
        "w_out": [value / count for value in grad_w_out],
        "b_out": grad_b_out / count,
    }


def apply_gradient(net, grad, rate):
    # Move every parameter one gradient-descent step downhill.
    for j in range(len(net["w_hidden"])):
        net["w_hidden"][j][0] -= rate * grad["w_hidden"][j][0]
        net["w_hidden"][j][1] -= rate * grad["w_hidden"][j][1]
        net["b_hidden"][j] -= rate * grad["b_hidden"][j]
        net["w_out"][j] -= rate * grad["w_out"][j]
    net["b_out"] -= rate * grad["b_out"]


def train_network(net, data, rate, steps):
    # Train the network on the supplied training data only.
    for _ in range(steps):
        apply_gradient(net, gradient(net, data), rate)
    return loss(net, data)


def predict(net, inputs):
    # Convert the network output into a 0-or-1 prediction.
    _, output = forward(net, inputs)
    return 1 if output >= 0.5 else 0


def network_accuracy(net, data):
    # Return the percentage of records the network classifies correctly.
    correct = sum(predict(net, inputs) == label for inputs, label in data)
    return 100 * correct / len(data)


def majority_label(data):
    # Return the commoner label in the supplied training data.
    ones = sum(label for _, label in data)
    return 1 if ones > len(data) - ones else 0


def constant_accuracy(data, label):
    # Return the accuracy obtained by predicting one label for everyone.
    correct = sum(actual == label for _, actual in data)
    return 100 * correct / len(data)


def hand_rule_accuracy(data):
    # Return the accuracy of the hand-written study-and-attendance rule.
    correct = 0
    for (study, attend), label in data:
        prediction = 1 if study > STUDY_CUT and attend > ATTEND_CUT else 0
        if prediction == label:
            correct += 1
    return 100 * correct / len(data)


def trained_result(hidden, rate, train_data, test_data, seed=11):
    # Train a fresh network and return its loss and both accuracies.
    net = new_network(hidden=hidden, seed=seed)
    final_loss = train_network(net, train_data, rate=rate, steps=TRAIN_STEPS)
    return (
        final_loss,
        network_accuracy(net, train_data),
        network_accuracy(net, test_data),
    )


def main():
    # Build the data, compare the baselines and network, then run both sweeps.
    data, threshold = build_dataset()
    passed = sum(label for _, label in data)
    train_raw, test_raw = split(data, 0.7)
    train_data = scale(train_raw)
    test_data = scale(test_raw)

    print(f"ROLL NUMBER {ROLL_NUMBER}   threshold {threshold:.2f}   passed {passed} of 200")

    common_label = majority_label(train_raw)
    majority_score = constant_accuracy(test_raw, common_label)
    rule_train = hand_rule_accuracy(train_raw)
    rule_test = hand_rule_accuracy(test_raw)
    _, network_train, network_test = trained_result(
        hidden=4, rate=1.0, train_data=train_data, test_data=test_data
    )

    print(f"\nmajority label in training data: {common_label}")
    print(f"hand-written rule: study > {STUDY_CUT:.0f} and attend > {ATTEND_CUT:.0f}")
    print("\nEVERY METHOD, ON THE SAME HELD-OUT 60")
    print("method                          training   held-out")
    print(f"predict the commoner label           -       {majority_score:.1f}%")
    print(f"my hand-written rule              {rule_train:.1f}%     {rule_test:.1f}%")
    print(f"network, 4 hidden                 {network_train:.1f}%     {network_test:.1f}%")

    print("\nLEARNING RATE SWEEP")
    print("rate      loss     training   held-out")
    for rate in (0.01, 0.1, 0.5, 1.0, 5.0, 20.0, 100.0):
        final_loss, train_score, test_score = trained_result(
            hidden=4, rate=rate, train_data=train_data, test_data=test_data
        )
        print(f"{rate:<9g} {final_loss:.4f}   {train_score:.1f}%     {test_score:.1f}%")

    print("\nHIDDEN SIZE SWEEP")
    print("hidden    loss     training   held-out")
    for hidden in (1, 2, 4, 8):
        final_loss, train_score, test_score = trained_result(
            hidden=hidden, rate=1.0, train_data=train_data, test_data=test_data
        )
        print(f"{hidden:<9} {final_loss:.4f}   {train_score:.1f}%     {test_score:.1f}%")

    zero_net = zero_network(hidden=4)
    train_network(zero_net, train_data, rate=1.0, steps=TRAIN_STEPS)
    print("\nSTARTING AT ZERO")
    print("neuron     weight on study   weight on attendance")
    for index, weights in enumerate(zero_net["w_hidden"], start=1):
        print(f"hidden {index}   {weights[0]:.6f}          {weights[1]:.6f}")


if __name__ == "__main__":
    main()
