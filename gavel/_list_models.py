from google import genai
import os
client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY'))
for m in client.models.list():
    if 'flash' in m.name.lower() and ('2.0' in m.name or '2.5' in m.name):
        print(m.name)
