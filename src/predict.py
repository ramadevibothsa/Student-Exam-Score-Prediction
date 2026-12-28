
import json

MODEL_PATH = "models/random_forest_model.json"


def load_model():

    with open(MODEL_PATH, "r") as file:
        return json.load(file)


def predict_score(studytime, failures, absences, g1, g2):

    model = load_model()

    input_values = [
        float(studytime),
        float(failures),
        float(absences),
        float(g1),
        float(g2)
    ]

    predictions = []

    for tree in model["trees"]:

        node = 0

        while tree["children_left"][node] != -1:

            feature_index = tree["feature"][node]
            threshold = tree["threshold"][node]

            if input_values[feature_index] <= threshold:
                node = tree["children_left"][node]
            else:
                node = tree["children_right"][node]

        predictions.append(tree["value"][node])

    final_prediction = sum(predictions) / len(predictions)

    final_prediction = max(0, min(20, final_prediction))

    return round(final_prediction, 2)
