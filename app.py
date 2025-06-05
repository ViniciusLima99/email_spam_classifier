from flask import Flask, render_template, request, jsonify
import pickle
from pathlib import Path

flask_path = Path(__file__).parent
clf = pickle.load(open(flask_path / 'models/model (1).pkl', 'rb'))
cv = pickle.load(open(flask_path / 'models/vectorizer (3).pkl', 'rb'))

app = Flask(__name__)
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    email = request.form.get('email')
    tokenlized_email = cv.transform([email])
    prediction = clf.predict(tokenlized_email) 
    prediction = 1 if prediction == 1 else -1
    return render_template("index.html", prediction=prediction, email=email)

@app.route('/api/predict', methods=['POST'])
def predict_api():
    data = request.get_json(force=True)  
    email = data['content']
    tokenized_email = cv.transform([email]) # X 
    prediction = clf.predict(tokenized_email)
    
    prediction = 1 if prediction == 1 else -1
    return jsonify({'prediction': prediction, 'email': email}) 


if __name__ == '__main__':
    app.run(debug=True)