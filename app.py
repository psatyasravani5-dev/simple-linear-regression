from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("hw_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:
        height = float(request.form["height"])

        prediction = model.predict(np.array([[height]]))

        predicted_weight = round(prediction[0], 2)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Weight: {predicted_weight} kg"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)