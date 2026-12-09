from flask import Flask, render_template, request
import sqlite3
import os
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

os.makedirs('database', exist_ok=True)

model = LinearRegression()
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([10, 20, 30, 40, 50, 60])
model.fit(X, y)

def create_database():
    conn = sqlite3.connect('database/predictions.db')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_value REAL,
            prediction REAL,
            date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

create_database()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        value = float(request.form['input_value'])
        result = model.predict([[value]])[0]

        conn = sqlite3.connect('database/predictions.db')
        conn.execute(
            'INSERT INTO predictions (input_value, prediction) VALUES (?, ?)',
            (value, round(result, 2))
        )
        conn.commit()
        conn.close()

        return render_template(
            'result.html',
            value=value,
            result=round(result, 2)
        )
    except ValueError:
        return "Please enter a valid number."

@app.route('/history')
def history():
    conn = sqlite3.connect('database/predictions.db')
    records = conn.execute(
        'SELECT * FROM predictions ORDER BY id DESC'
    ).fetchall()
    conn.close()

    return render_template('history.html', records=records)

if __name__ == '__main__':
    app.run(debug=True)