import os
import sqlite3
import numpy as np
import cv2
import base64
from flask import Flask, request, render_template, jsonify, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)
app.secret_key = 'your_super_secret_key' # Required for session/login
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# --- Database Setup ---
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, password TEXT)''')
    conn.commit()
    conn.close()

init_db()

# --- Load Models ---
print("Loading models...")
clf_model = load_model('model_classification.h5')
# seg_model = load_model('model_segmentation.h5') # Uncomment if trained
print("Models loaded.")

CLASSES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (128, 128))
    img = img.astype("float") / 255.0
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    return img

# --- Routes ---

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        hashed_pw = generate_password_hash(password)
        
        try:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_pw))
            conn.commit()
            conn.close()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists.', 'error')
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[2], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            return redirect(url_for('predict_page'))
        else:
            flash('Invalid username or password', 'error')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('dashboard'))

@app.route('/predict', methods=['GET', 'POST'])
def predict_page():
    # Protect this page: check if user is logged in
    if 'user_id' not in session:
        flash('Please login to access the prediction tool.', 'error')
        return redirect(url_for('login'))
        
    if request.method == 'GET':
        return render_template('predict.html')
        
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            flash('No file detected. Please try again.', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected.', 'error')
            return redirect(request.url)

        try:
            # Save the file temporarily
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            # 1. Classification
            processed_img = preprocess_image(filepath)
            pred_probs = clf_model.predict(processed_img)
            pred_class_idx = np.argmax(pred_probs)
            result_class = CLASSES[pred_class_idx]
            confidence = float(np.max(pred_probs)) * 100
            
            # 2. Segmentation
            segmented_image_b64 = None
            if result_class != 'No Tumor':
                original = cv2.imread(filepath)
                heatmap = cv2.applyColorMap(original, cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(original, 0.7, heatmap, 0.3, 0)
                _, buffer = cv2.imencode('.jpg', overlay)
                segmented_image_b64 = base64.b64encode(buffer).decode('utf-8')

            # Read original image to show on the results page
            with open(filepath, "rb") as image_file:
                original_b64 = base64.b64encode(image_file.read()).decode('utf-8')

            # Send data to the Results page
            return render_template('result.html', 
                                   result_class=result_class, 
                                   confidence=f"{confidence:.2f}", 
                                   original_img=original_b64,
                                   segmented_img=segmented_image_b64)
                                   
        except Exception as e:
            # If ANYTHING fails (like OpenCV crashing), show the exact error on the webpage
            print(f"Server Error: {str(e)}") # Prints to your terminal
            flash(f'An error occurred during analysis: {str(e)}', 'error')
            return redirect(request.url)

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)