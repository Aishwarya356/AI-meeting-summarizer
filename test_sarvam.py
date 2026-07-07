import requests

API_KEY = "sk_iyq32bh8_OVq2ZW1o5cVbDJph0al3Uasx"
API_URL = "https://api.sarvam.ai/translate"

# Test with Hindi instead — Sarvam only supports Indian languages
test_text = "कानून के सामने एक द्वारपाल खड़ा है"

headers = {
    "api-subscription-key": API_KEY,
    "Content-Type": "application/json"
}

payload = {
    "input": test_text,
    "source_language_code": "hi-IN",  # explicit Hindi
    "target_language_code": "en-IN",
    "model": "mayura:v1",
    "mode": "formal"
}

response = requests.post(API_URL, json=payload, headers=headers)
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")