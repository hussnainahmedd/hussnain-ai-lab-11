"""Task 1: a perceptron, its learning rule, and a brute-force XOR check."""

AND_GATE = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]
OR_GATE = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]
XOR_GATE = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]


def neuron(inputs, weights, bias):
    # Return 1 when the weighted sum plus bias is above zero, otherwise 0.
    total = bias
    for value, weight in zip(inputs, weights):
        total += value * weight
    return 1 if total > 0 else 0


def train_perceptron(data, rate, epochs):
    # Train from zero weights and record the mistakes made in every epoch.
    weights = [0.0] * len(data[0][0])
    bias = 0.0
    mistakes_by_epoch = []

    for _ in range(epochs):
        mistakes = 0
        for inputs, target in data:
            prediction = neuron(inputs, weights, bias)
            error = target - prediction
            if error != 0:
                mistakes += 1
                for index, value in enumerate(inputs):
                    weights[index] += rate * error * value
                bias += rate * error
        mistakes_by_epoch.append(mistakes)

    return weights, bias, mistakes_by_epoch


def gate_name(weights, bias):
    # Identify whether the given weights and bias produce AND or OR.
    outputs = tuple(neuron(inputs, weights, bias) for inputs, _ in AND_GATE)
    if outputs == tuple(target for _, target in AND_GATE):
        return "AND"
    if outputs == tuple(target for _, target in OR_GATE):
        return "OR"
    return "neither"


def first_clean_epoch(mistakes_by_epoch):
    # Return the first epoch number with no mistakes, or None if there is none.
    for epoch, mistakes in enumerate(mistakes_by_epoch, start=1):
        if mistakes == 0:
            return epoch
    return None


def wrong_count(data, weights, bias):
    # Count how many examples the current weights and bias classify wrongly.
    return sum(neuron(inputs, weights, bias) != target for inputs, target in data)


def brute_force_best(data):
    # Search a grid of weights and biases and return the best score found.
    values = [step / 4 for step in range(-8, 9)]
    best_score = -1
    tested = 0
    for w1 in values:
        for w2 in values:
            for bias in values:
                tested += 1
                score = len(data) - wrong_count(data, [w1, w2], bias)
                if score > best_score:
                    best_score = score
    return tested, best_score


def format_weights(weights):
    # Format weights with two decimal places for the output table.
    return "[" + ", ".join(f"{weight:.2f}" for weight in weights) + "]"


def main():
    # Run the hand-set, learned, XOR and brute-force sections in order.
    print("WEIGHTS SET BY HAND")
    print(f"weights [1, 1] bias -1.5  ->  gate: {gate_name([1, 1], -1.5)}")
    print(f"weights [1, 1] bias -0.5  ->  gate: {gate_name([1, 1], -0.5)}")

    print("\nLEARNED FROM ZERO")
    print("gate   epochs to no mistakes   final weights      bias")
    for name, data in (("AND", AND_GATE), ("OR", OR_GATE)):
        weights, bias, mistakes = train_perceptron(data, rate=0.1, epochs=100)
        epoch = first_clean_epoch(mistakes)
        print(f"{name:<6} {epoch:<23} {format_weights(weights):<18} {bias:.2f}")

    xor_weights, xor_bias, xor_mistakes = train_perceptron(
        XOR_GATE, rate=0.1, epochs=50
    )
    print("\nXOR, 50 EPOCHS")
    print("mistakes per epoch : " + " ".join(str(value) for value in xor_mistakes[:10]))
    print(f"still wrong at the end : {wrong_count(XOR_GATE, xor_weights, xor_bias)} of 4")

    tested, best_xor = brute_force_best(XOR_GATE)
    _, best_and = brute_force_best(AND_GATE)
    print("\nBRUTE FORCE OVER ALL THE LINES")
    print(f"combinations tested : {tested}")
    print(f"best score on XOR   : {best_xor} of 4")
    print(f"best score on AND   : {best_and} of 4")


if __name__ == "__main__":
    main()
