from flask import Flask, request, jsonify
import pickle
import numpy as np

# ============================================
# 🔹 Initialize Flask App
# ============================================
app = Flask(__name__)

# ============================================
# 🔹 Load Model, Vectorizer, and Encoder
# ============================================
try:
    with open("career_rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ Random Forest model loaded successfully.")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    model = None

try:
    with open("career_tfidf.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    print("✅ TF-IDF vectorizer loaded successfully.")
except Exception as e:
    print(f"❌ Failed to load TF-IDF Vectorizer: {e}")
    vectorizer = None

try:
    with open("career_label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    print("✅ Label Encoder loaded successfully.")
except Exception as e:
    print(f"⚠️ Label Encoder not loaded: {e}")
    le = None


# ============================================
# 🔹 API Home Route
# ============================================
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Career Prediction API is running 🚀"})


# ============================================
# 🔹 Prediction Route
# ============================================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if model is None or vectorizer is None:
            return jsonify({"error": "Model or vectorizer not loaded properly"}), 500

        data = request.get_json()

        # Extract the 4 input fields
        course = data.get("course", "")
        specialization = data.get("specialization", "")
        interests = data.get("interests", "")
        skills = data.get("skills", "")

        # Validate inputs
        if not any([course, specialization, interests, skills]):
            return jsonify({"error": "All input fields are empty"}), 400

        # Combine features (same as training)
        combined_input = f"{course} {specialization} {interests} {skills}".strip()

        # TF-IDF transform
        X_input = vectorizer.transform([combined_input])

        # Predict with Random Forest
        prediction = model.predict(X_input)[0]

        # Convert numpy/int types
        if isinstance(prediction, (np.generic, np.ndarray)):
            prediction = prediction.item()

        # Decode label if encoder exists
        if le is not None:
            prediction = le.inverse_transform([prediction])[0]
        else:
            prediction = str(prediction)

        # Return as JSON
        return jsonify({"predicted_career": prediction})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================
# 🔹 Run Flask App
# ============================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
