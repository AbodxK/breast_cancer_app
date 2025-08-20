from flask import Flask, render_template, request
import os
from ultralytics import YOLO
from PIL import Image
import uuid
from fpdf import FPDF

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

model = YOLO('model/best.pt')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return 'No image uploaded', 400

    file = request.files['image']
    if file.filename == '':
        return 'No selected image', 400

    # Save uploaded image
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(image_path)

    # Run YOLOv8 detection
    results = model(image_path)
    rendered_image = results[0].plot()
    rendered_filename = f"result_{filename}"
    rendered_path = os.path.join(app.config['UPLOAD_FOLDER'], rendered_filename)
    Image.fromarray(rendered_image).save(rendered_path)

    # Get patient name
    patient_name = request.form.get("patient_name")

    # ✅ Generate PDF report with image
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.multi_cell(0, 10, f"Patient Name: {patient_name}")
    pdf.multi_cell(0, 10, "Diagnosis: Breast cancer detection completed using YOLOv8.")
    pdf.multi_cell(0, 10, "This is an automated diagnostic output. Please consult a certified medical professional.")

    # Add image to PDF
    rendered_image_path = os.path.join(app.config['UPLOAD_FOLDER'], rendered_filename)
    pdf.image(rendered_image_path, x=10, y=None, w=180)

    # Save PDF
    pdf_filename = f"{patient_name.replace(' ', '_')}_report.pdf"
    pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf_filename)
    pdf.output(pdf_path)

    return render_template(
        'result.html',
        patient_name=patient_name,
        prediction_text="Breast cancer detection completed.",
        original_image=filename,
        result_image=rendered_filename,
        report_pdf=pdf_filename
    )

if __name__ == '__main__':
    app.run(debug=True)
