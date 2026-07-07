import os
import tempfile
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from processor import process_audio
import boto3
from dotenv import load_dotenv

# Load .env variables
load_dotenv()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

ALLOWED_EXTENSIONS = {'mp3', 'wav', 'm4a', 'ogg', 'flac'}
BUCKET_NAME = os.environ.get("BUCKET_NAME", "meeting-summarizer-ai")
TRANSCRIPT_FOLDER = "transcripts/"
SUMMARY_FOLDER = "summaries/"

s3 = boto3.client('s3')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def upload():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file uploaded'}), 400
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    filename = secure_filename(file.filename)
    local_path = os.path.join(tempfile.gettempdir(), filename)
    file.save(local_path)
    transcript, summary = process_audio(local_path, filename)
    if os.path.exists(local_path):
        os.remove(local_path)
    return jsonify({'message': f'Processed: {filename}', 'transcript': transcript, 'summary': summary})

@app.route('/process_s3', methods=['POST'])
def process_from_s3():
    data = request.get_json()
    s3_key = data.get('s3_key')
    filename = data.get('filename')
    bucket = data.get('bucket', BUCKET_NAME)
    if not s3_key or not filename:
        return jsonify({'error': 'Missing s3_key or filename'}), 400
    local_path = os.path.join(tempfile.gettempdir(), filename)
    s3.download_file(bucket, s3_key, local_path)
    transcript, summary = process_audio(local_path, filename)
    if os.path.exists(local_path):
        os.remove(local_path)
    return jsonify({'message': f'Processed {filename}', 'transcript': transcript, 'summary': summary})

@app.route('/results/<filename>', methods=['GET'])
def get_results(filename):
    transcript_key = f"{TRANSCRIPT_FOLDER}{filename}.txt"
    summary_key = f"{SUMMARY_FOLDER}{filename}.txt"
    try:
        local_transcript = os.path.join(tempfile.gettempdir(), f"{filename}_transcript.txt")
        s3.download_file(BUCKET_NAME, transcript_key, local_transcript)
        with open(local_transcript, 'r', encoding='utf-8') as f:
            transcript = f.read()
        os.remove(local_transcript)
        local_summary = os.path.join(tempfile.gettempdir(), f"{filename}_summary.txt")
        s3.download_file(BUCKET_NAME, summary_key, local_summary)
        with open(local_summary, 'r', encoding='utf-8') as f:
            summary = f.read()
        os.remove(local_summary)
        return jsonify({'transcript': transcript, 'summary': summary})
    except Exception as e:
        return jsonify({'error': str(e)}), 404

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=False)
    