from flask import Flask, render_template, request
import urllib.parse
import os
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/check', methods=['POST'])
def check():
    user_text = request.form.get('user_text', '')
    photo = request.files.get('photo')

    result = "Your claim is ready for fact-checking."
    analysis_result = ""

    if photo and photo.filename:
        filename = secure_filename(photo.filename)
        file_path = os.path.join(
            app.config['UPLOAD_FOLDER'], filename
        )

        photo.save(file_path)

        try:
            image = Image.open(file_path)
            width, height = image.size

            analysis_result = (
                f"Photo uploaded successfully! "
                f"Image size: {width} x {height}"
            )

        except Exception:
            analysis_result = "Unable to read this image file."

    search_url = (
        "https://toolbox.google.com/factcheck/explorer?q="
        + urllib.parse.quote(user_text)
    )

    return render_template(
        'index.html',
        result=result if user_text else "",
        search_url=search_url,
        user_text=user_text,
        analysis_result=analysis_result
    )


if __name__ == '__main__':
    app.run(debug=True)