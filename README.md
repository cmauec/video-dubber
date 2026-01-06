# Video Dubbing Scripts

Python scripts for automatic video dubbing from English to Spanish.

## Available Versions

### 1. `dubbing_vertex.py` - Production (Recommended)
Uses **Vertex AI** and **Google Cloud Text-to-Speech**

**Advantages:**
- ✅ Much higher rate limits (no rate limit issues)
- ✅ High-quality Neural2 voices
- ✅ Faster (no waiting between requests)
- ✅ Ideal for production

**Requires:**
- GCP Service Account with permissions
- `GOOGLE_APPLICATION_CREDENTIALS` variable in `.env`

**Usage:**
```bash
python dubbing_vertex.py video.mp4
python dubbing_vertex.py video.mp4 -o output.mp4
python dubbing_vertex.py video.mp4 -v es-ES-Neural2-A  # Female voice
```

**Available voices:**
- `es-ES-Neural2-A` - Female (Spain)
- `es-ES-Neural2-B` - Male (Spain) [default]
- `es-MX-Neural2-C` - Female (Mexico)

---

### 2. `dubbing_gemini.py` - Development/Testing
Uses **Gemini API** and **edge-tts**

**Advantages:**
- ✅ Easier to set up (API key only)
- ✅ Free with Gemini API key
- ✅ No GCP required

**Disadvantages:**
- ⚠️ Limited to 10 requests/min for TTS
- ⚠️ Slower (10s waits between segments)
- ⚠️ Testing/development only

**Requires:**
- Gemini API key
- `GEMINI_API_KEY` variable in `.env`

**Usage:**
```bash
python dubbing_gemini.py video.mp4
python dubbing_gemini.py video.mp4 -o output.mp4
python dubbing_gemini.py video.mp4 -v es-MX-DaliaNeural
```

**Available voices:**
- `es-ES-AlvaroNeural` - Male (Spain) [default]
- `es-ES-ElviraNeural` - Female (Spain)
- `es-MX-DaliaNeural` - Female (Mexico)
- `es-MX-JorgeNeural` - Male (Mexico)

---

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Install ffmpeg:
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your credentials
```

---

## Configuration

### For `dubbing_vertex.py`:

1. Create a Service Account in GCP:
   - Go to: https://console.cloud.google.com/iam-admin/serviceaccounts?project=cmau-ai
   - Create a service account
   - Grant permissions: "Vertex AI User" + "Cloud Text-to-Speech API User"
   - Download the JSON key

2. Configure `.env`:
```
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account-key.json
```

### For `dubbing_gemini.py`:

1. Get Gemini API key:
   - Go to: https://aistudio.google.com/apikey

2. Configure `.env`:
```
GEMINI_API_KEY=your_api_key_here
```

---

## Features

Both versions include:

- ✅ Transcription with Whisper (precise timestamps)
- ✅ Translation with Gemini
- ✅ Audio-video synchronization
- ✅ Automatic speed adjustment if needed
- ✅ Robust error handling

---

## Examples

**Basic dubbing:**
```bash
python dubbing_vertex.py "1. Overview.mp4"
# Generates: 1. Overview_dubbed.mp4
```

**With specific voice:**
```bash
python dubbing_vertex.py video.mp4 -v es-ES-Neural2-A
```

**With custom output file:**
```bash
python dubbing_vertex.py video.mp4 -o my_dubbed_video.mp4
```

---

## Notes

- Temporary files are saved in `dubbing_temp/` if an error occurs
- If everything goes well, they are automatically deleted
- The resulting video maintains the quality of the original
- Synchronization uses Whisper timestamps
