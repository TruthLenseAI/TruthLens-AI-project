from flask import (
    Flask, render_template, request, send_from_directory,
    redirect, url_for, session, flash
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image, UnidentifiedImageError
from datetime import datetime
import torch
import cv2
import os
import uuid
import sqlite3

app = Flask(__name__)

app.secret_key = os.environ.get(
    "TRUTHLENS_SECRET_KEY",
    "truthlens-local-development-key-change-before-deployment"
)

UPLOAD_FOLDER = os.path.join(app.root_path, "uploads")
DATABASE = os.path.join(app.root_path, "truthlens.db")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
VIDEO_EXTENSIONS = {"mp4", "mov", "avi"}

MODEL_NAME = "delpot/steganograph-ia-detector"


# ---------------- DATABASE ----------------

def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_db()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            type TEXT NOT NULL,
            image_url TEXT,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            filename TEXT NOT NULL,
            frames INTEGER DEFAULT 0,
            date TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    connection.commit()
    connection.close()


init_db()


# ---------------- LOGIN REQUIRED ----------------

def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return function(*args, **kwargs)
    return wrapper


# ---------------- LOAD AI MODEL ----------------

print("Loading AI Detection Model...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
model.eval()

print("AI Model Loaded Successfully!")


# ---------------- COMMON FUNCTIONS ----------------

def allowed_file(filename, extensions):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in extensions
    )


def classify_label(label):
    label = str(label).lower()

    if any(word in label for word in
           ["ai", "fake", "generated", "synthetic"]):
        return "AI Generated"

    if any(word in label for word in
           ["real", "authentic", "natural", "camera"]):
        return "Real"

    return "Uncertain"


def analyze_image(file_path):
    image = Image.open(file_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)[0]
    predicted_id = int(torch.argmax(probabilities).item())

    confidence = float(probabilities[predicted_id].item()) * 100
    prediction = model.config.id2label[predicted_id]

    return classify_label(prediction), round(confidence, 2)


def analyze_video(file_path):
    video = cv2.VideoCapture(file_path)

    if not video.isOpened():
        raise ValueError("Unable to open video")

    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        video.release()
        raise ValueError("Invalid video")

    frame_positions = [
        int(total_frames * fraction)
        for fraction in (0.10, 0.30, 0.50, 0.70, 0.90)
    ]

    results = []

    try:
        for position in frame_positions:
            video.set(cv2.CAP_PROP_POS_FRAMES, position)
            success, frame = video.read()

            if not success:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)

            inputs = processor(image, return_tensors="pt")

            with torch.no_grad():
                outputs = model(**inputs)

            probabilities = torch.softmax(outputs.logits, dim=-1)[0]
            predicted_id = int(torch.argmax(probabilities).item())

            prediction = model.config.id2label[predicted_id]
            confidence = float(probabilities[predicted_id].item()) * 100

            results.append({
                "prediction": classify_label(prediction),
                "confidence": round(confidence, 2)
            })
    finally:
        video.release()

    if not results:
        raise ValueError("No video frames could be analyzed")

    real_frames = sum(
        1 for item in results if item["prediction"] == "Real"
    )

    ai_frames = sum(
        1 for item in results if item["prediction"] == "AI Generated"
    )

    average_confidence = sum(
        item["confidence"] for item in results
    ) / len(results)

    if real_frames > ai_frames:
        video_prediction = "Real"
    elif ai_frames > real_frames:
        video_prediction = "AI Generated"
    else:
        video_prediction = "Mixed / Uncertain"

    return results, round(average_confidence, 2), video_prediction


# ---------------- SAVE ANALYSIS ----------------

def save_analysis(
    analysis_type,
    filename,
    prediction,
    confidence,
    image_url="",
    frames=0
):
    connection = get_db()

    connection.execute("""
        INSERT INTO analyses (
            user_id, type, image_url, prediction,
            confidence, filename, frames, date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session["user_id"],
        analysis_type,
        image_url,
        prediction,
        confidence,
        filename,
        frames,
        datetime.now().strftime("%d-%m-%Y %I:%M %p")
    ))

    connection.commit()
    connection.close()


# ---------------- USER HISTORY ----------------

def get_user_history():
    connection = get_db()

    rows = connection.execute("""
        SELECT *
        FROM analyses
        WHERE user_id = ?
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()

    connection.close()

    return [dict(row) for row in rows]


# ---------------- STATISTICS ----------------

def get_statistics(history):

    stats = {
        "total": 0,
        "total_images": 0,
        "total_videos": 0,
        "real": 0,
        "ai_generated": 0,
        "uncertain_images": 0,
        "real_videos": 0,
        "ai_generated_videos": 0,
        "uncertain_videos": 0,
        "total_video_frames": 0
    }

    for item in history:

        prediction = item["prediction"]

        if item["type"] == "image":

            stats["total_images"] += 1

            if prediction == "Real":
                stats["real"] += 1

            elif prediction == "AI Generated":
                stats["ai_generated"] += 1

            else:
                stats["uncertain_images"] += 1

        elif item["type"] == "video":

            stats["total_videos"] += 1
            stats["total_video_frames"] += item["frames"]

            if prediction == "Real":
                stats["real_videos"] += 1

            elif prediction == "AI Generated":
                stats["ai_generated_videos"] += 1

            else:
                stats["uncertain_videos"] += 1

    stats["total"] = stats["total_images"]

    return stats


def render_home(**kwargs):
    history = get_user_history()

    return render_template(
        "index.html",
        history=history,
        stats=get_statistics(history),
        **kwargs
    )


# ---------------- REGISTRATION ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not password or not confirm_password:
            flash("Please fill in all fields.")
            return render_template("register.html")

        if len(username) < 3:
            flash("Username must contain at least 3 characters.")
            return render_template("register.html")

        if len(password) < 8:
            flash("Password must contain at least 8 characters.")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.")
            return render_template("register.html")

        connection = get_db()

        try:
            hashed_password = generate_password_hash(password)

            connection.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, hashed_password)
            )

            connection.commit()
            flash("Registration successful! Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("This username is already registered.")
            return render_template("register.html")

        finally:
            connection.close()

    return render_template("register.html")


# ---------------- LOGIN ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        connection = get_db()

        user = connection.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,)
        ).fetchone()

        connection.close()

        if user and check_password_hash(user["password"], password):

            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]

            return redirect(url_for("home"))

        flash("Invalid username or password.")

    return render_template("login.html")


# ---------------- LOGOUT ----------------

@app.route("/logout")
@login_required
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------------- DASHBOARD ----------------

@app.route("/")
@login_required
def home():
    return render_home()


# ---------------- IMAGE DETECTION ----------------

@app.route("/check", methods=["POST"])
@login_required
def check():

    if "file" not in request.files:
        return render_home(message="Please select an image!")

    file = request.files["file"]

    if not file.filename:
        return render_home(message="Please select an image!")

    if not allowed_file(file.filename, IMAGE_EXTENSIONS):
        return render_home(
            message="Please upload JPG, JPEG, PNG or WEBP image only!"
        )

    filename = secure_filename(file.filename)
    unique_name = str(uuid.uuid4()) + "_" + filename
    file_path = os.path.join(UPLOAD_FOLDER, unique_name)

    file.save(file_path)

    image_url = "/uploads/" + unique_name

    try:
        prediction, confidence = analyze_image(file_path)

        save_analysis(
            analysis_type="image",
            filename=filename,
            prediction=prediction,
            confidence=confidence,
            image_url=image_url
        )

        return render_home(
            message="Image analysis completed successfully!",
            image_url=image_url,
            prediction=prediction,
            confidence=confidence
        )

    except (UnidentifiedImageError, OSError, ValueError):
        return render_home(
            message="Unable to read this image. Please try another image!"
        )

    except Exception as error:
        print("Image Analysis Error:", error)

        return render_home(
            message="Something went wrong during image analysis."
        )


# ---------------- VIDEO DETECTION ----------------

@app.route("/check-video", methods=["POST"])
@login_required
def check_video():

    if "video" not in request.files:
        return render_home(message="Please select a video!")

    file = request.files["video"]

    if not file.filename:
        return render_home(message="Please select a video!")

    if not allowed_file(file.filename, VIDEO_EXTENSIONS):
        return render_home(
            message="Please upload MP4, MOV or AVI video!"
        )

    filename = secure_filename(file.filename)
    unique_name = str(uuid.uuid4()) + "_" + filename
    file_path = os.path.join(UPLOAD_FOLDER, unique_name)

    file.save(file_path)

    try:
        results, average_confidence, video_prediction = analyze_video(file_path)

        save_analysis(
            analysis_type="video",
            filename=filename,
            prediction=video_prediction,
            confidence=average_confidence,
            frames=len(results)
        )

        return render_home(
            message="Video frame analysis completed!",
            video_results=results,
            video_confidence=average_confidence,
            video_prediction=video_prediction,
            video_filename=filename
        )

    except Exception as error:
        print("Video Analysis Error:", error)

        return render_home(
            message="Unable to analyze this video. Please try another one!"
        )


# ---------------- UPLOADS ----------------

@app.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# ---------------- FILE SIZE ERROR ----------------

@app.errorhandler(413)
def file_too_large(error):

    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_home(
        message="File is too large! Maximum upload size is 100 MB."
    ), 413


if __name__ == "__main__":
    app.run(debug=True)