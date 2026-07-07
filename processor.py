import os
import tempfile
import boto3
import whisper
import requests
import pathlib
from dotenv import load_dotenv

# Force explicit path so .env is always found
BASE_DIR = pathlib.Path(__file__).parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

s3 = boto3.client('s3')
BUCKET_NAME = os.environ.get("BUCKET_NAME", "meeting-summarizer-ai")
AUDIO_FOLDER = "audio/"
TRANSCRIPT_FOLDER = "transcripts/"
SUMMARY_FOLDER = "summaries/"

SARVAM_API_KEY = os.environ.get("SARVAM_API_KEY")
SARVAM_API_URL = os.environ.get("SARVAM_API_URL", "https://api.sarvam.ai/translate")
SARVAM_STT_ENDPOINT = os.environ.get("SARVAM_STT_ENDPOINT", "https://api.sarvam.ai/speech-to-text")

# Sarvam only supports these Indian languages
INDIAN_LANGUAGE_CODES = {
    "hi", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"
}

print("Loading Whisper model...")
whisper_model = whisper.load_model("tiny")
print("Model loaded. Ready!")

def upload_to_s3(file_path, s3_key):
    try:
        s3.upload_file(file_path, BUCKET_NAME, s3_key)
        print(f"Uploaded to S3: {s3_key}")
    except Exception as e:
        print(f"S3 Upload Error: {e}")

def detect_language(audio_path):
    """Use Whisper to detect the language of the audio"""
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(whisper_model.device)
    _, probs = whisper_model.detect_language(mel)
    detected = max(probs, key=probs.get)
    print(f"Detected language: {detected}")
    return detected

def speech_to_text_sarvam(audio_path, source_lang):
    """
    Use Sarvam API for speech-to-text transcription of Indian languages.
    Falls back to Whisper if Sarvam fails.
    """
    if not SARVAM_API_KEY:
        print(f"No Sarvam API key, falling back to Whisper for {source_lang}")
        return None

    stt_url = os.environ.get("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text")
    
    try:
        print(f"Using Sarvam for speech-to-text ({source_lang})...")
        
        with open(audio_path, "rb") as audio_file:
            # Determine MIME type based on file extension
            file_ext = os.path.splitext(audio_path)[1].lower()
            mime_types = {
                ".mp3": "audio/mpeg",
                ".wav": "audio/wav",
                ".m4a": "audio/x-m4a",
                ".ogg": "audio/ogg",
                ".flac": "audio/flac",
                ".aac": "audio/aac",
            }
            mime_type = mime_types.get(file_ext, "audio/mpeg")
            
            # Send file with explicit MIME type
            filename = os.path.basename(audio_path)
            files = {"file": (filename, audio_file, mime_type)}
            headers = {"api-subscription-key": SARVAM_API_KEY}
            params = {
                "language_code": f"{source_lang}-IN",
            }
            
            response = requests.post(
                stt_url,
                files=files,
                headers=headers,
                params=params,
                timeout=60
            )
            print(f"Sarvam STT status: {response.status_code}")
            
            if response.status_code != 200:
                print(f"Sarvam API error response: {response.text}")
            
            response.raise_for_status()
            
            data = response.json()
            # Extract transcript from response
            transcript = data.get("transcript") or data.get("text") or ""
            
            if transcript:
                print(f"Sarvam transcription complete. Length: {len(transcript)} characters")
                return transcript.strip()
            else:
                print("Sarvam returned empty transcript")
                return None
                
    except Exception as e:
        print(f"Sarvam speech-to-text error: {e}. Falling back to Whisper.")
        return None

def speech_to_text(audio_path, source_lang=None):
    """
    Transcribe audio.
    - For Indian languages: try Sarvam first, fallback to Whisper
    - For English: use Whisper directly
    - For non-Indian languages: use Whisper translate mode to get English
    """
    print(f"Transcribing: {audio_path}")
    
    # Try Sarvam for Indian languages
    if source_lang and source_lang in INDIAN_LANGUAGE_CODES:
        sarvam_result = speech_to_text_sarvam(audio_path, source_lang)
        if sarvam_result:
            return sarvam_result
        # Falls through to Whisper if Sarvam fails
    
    # Use Whisper for English and non-Indian languages
    if source_lang and source_lang != "en" and source_lang not in INDIAN_LANGUAGE_CODES:
        print(f"Non-Indian language ({source_lang}) detected — using Whisper translate mode")
        result = whisper_model.transcribe(audio_path, task="translate")
    else:
        result = whisper_model.transcribe(audio_path, task="transcribe")
    
    transcript = result["text"].strip()
    print(f"Transcription complete. Length: {len(transcript)} characters")
    return transcript

def translate_text(text, source_lang=None):
    """
    Use Sarvam API for Indian languages.
    Skip translation if already English.
    For other languages, Whisper already translated in speech_to_text.
    """
    if not source_lang or source_lang == "en":
        print("Already English, skipping translation.")
        return text

    if source_lang not in INDIAN_LANGUAGE_CODES:
        print(f"Non-Indian language ({source_lang}), Whisper handled translation.")
        return text

    if not SARVAM_API_KEY:
        print("No Sarvam API key found, skipping translation.")
        return text

    print(f"Using Sarvam to translate {source_lang} to English...")

    def translate_chunk(chunk):
        headers = {
            "api-subscription-key": SARVAM_API_KEY,
            "Content-Type": "application/json"
        }
        payload = {
            "input": chunk,
            "source_language_code": f"{source_lang}-IN",
            "target_language_code": "en-IN",
            "model": "mayura:v1",
            "mode": "formal"
        }
        try:
            response = requests.post(
                SARVAM_API_URL, 
                json=payload,
                headers=headers, 
                timeout=30
            )
            print(f"Sarvam translation status: {response.status_code}")
            response.raise_for_status()
            result = response.json()
            translated = result.get("translated_text", chunk)
            print(f"Chunk translated: {len(translated)} chars")
            return translated
        except Exception as e:
            print(f"Sarvam translation error: {e}")
            return chunk  # fallback to original if API fails

    # Split into 900 char chunks to stay under Sarvam API limit
    chunks = [text[i:i+900] for i in range(0, len(text), 900)]
    translated_chunks = [translate_chunk(c) for c in chunks]
    result = " ".join(translated_chunks)
    print(f"Translation complete: {len(result)} chars total")
    return result

def summarize_text(transcript):
    sentences = [s.strip() for s in transcript.split(".") if len(s.strip()) > 30]
    words = transcript.lower().split()
    word_freq = {}
    stopwords = {"the","a","an","and","or","but","in","on","at","to","for",
                 "of","with","is","it","this","that","was","are","be","as",
                 "by","from","have","has","had","not","we","our","their",
                 "they","may","can","will","its","been","who","more","new",
                 "you","your","i","me","my","do","so","if","one","just",
                 "like","when","what","how","all","also","about","up","get"}
    for word in words:
        word = word.strip(".,!?;:").lower()
        if word and word not in stopwords:
            word_freq[word] = word_freq.get(word, 0) + 1
    scored = []
    for sentence in sentences:
        score = 0
        for word in sentence.lower().split():
            word = word.strip(".,!?;:")
            score += word_freq.get(word, 0)
        scored.append((score, sentence))
    top = sorted(scored, key=lambda x: x[0], reverse=True)[:4]
    top_sentences = [s for _, s in top]
    ordered = [s for s in sentences if s in top_sentences]
    if not ordered:
        return "No summary available."
    intro = ordered[0].strip().capitalize()
    if not intro.endswith("."):
        intro += "."
    key_points = []
    for s in ordered[1:-1]:
        clean = s.strip().capitalize()
        if not clean.endswith("."):
            clean += "."
        key_points.append("  * " + clean)
    conclusion = ordered[-1].strip().capitalize() if len(ordered) > 1 else ""
    if conclusion and not conclusion.endswith("."):
        conclusion += "."
    summary = f"Summary:\n{intro}\n\nKey Points:\n"
    summary += "\n".join(key_points) if key_points else "  * " + intro
    if conclusion and conclusion != intro:
        summary += f"\n\nConclusion:\n{conclusion}"
    return summary

def process_audio(local_audio_path, filename):
    base_name = os.path.splitext(filename)[0]

    # Step 1 — upload original audio to S3
    upload_to_s3(local_audio_path, AUDIO_FOLDER + filename)

    # Step 2 — detect language
    source_lang = detect_language(local_audio_path)

    # Step 3 — transcribe (Whisper translates non-Indian languages to English automatically)
    transcript = speech_to_text(local_audio_path, source_lang)

    # Step 4 — translate via Sarvam if Indian language
    translated_transcript = translate_text(transcript, source_lang)

    # Step 5 — summarize the English text
    summary = summarize_text(translated_transcript)

    # Step 6 — save transcript to S3
    transcript_file = os.path.join(tempfile.gettempdir(), base_name + ".txt")
    with open(transcript_file, "w", encoding="utf-8") as f:
        f.write(translated_transcript)
    upload_to_s3(transcript_file, TRANSCRIPT_FOLDER + base_name + ".txt")
    os.remove(transcript_file)

    # Step 7 — save summary to S3
    summary_file = os.path.join(tempfile.gettempdir(), base_name + "_summary.txt")
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(summary)
    upload_to_s3(summary_file, SUMMARY_FOLDER + base_name + ".txt")
    os.remove(summary_file)

    return translated_transcript, summary