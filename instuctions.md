# FastAPI Content Moderation/Validation Service

The goal is to build a **FastAPI** application that:

1. Accepts a POST request with:
   - `media_url` (string)
   - `prompt` (string)
   - `entity` (string)
   - `media_type` (string)
   - `description` (optional string)
2. Downloads the media (image or video) from `media_url`.
3. If the file is an image, process it directly.
4. If it’s a video, extract key frames.
5. Constructs a prompt and sends it (with the image/frame(s)) to a vision model (e.g., via AWS Bedrock’s Llama-based vision model).
6. Receives and aggregates the model’s output into final scores and an explanation.
7. Returns a JSON response with the scores and explanation.

Follow these **sequential instructions** so your AI code generator can build the project.

---

## 1. Create the Project Structure

### 

1. **Create** a folder called `fastapi-content-validation`.
2. Within that folder, **initialize** a Python project with a standard structure:

```
fastapi-content-validation/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── download.py
│   ├── extract.py
│   ├── model.py
│   ├── aggregator.py
│   └── prompt_builder.py
├── requirements.txt
├── README.md
├── .gitignore
└── ... (additional files as needed)
```

3. Make sure `app/main.py` is the primary entry point containing the **FastAPI** application and the endpoint definitions.

---

## 2. Populate `requirements.txt`

### 

Create a `requirements.txt` file (or a `pyproject.toml` if using Poetry) that includes (at minimum):

- `fastapi`
- `uvicorn`
- `requests`
- `pydantic`
- `ffmpeg-python` (or a similar library to handle video frame extraction)
- `boto3` (if you plan to integrate AWS services)

Example (for `requirements.txt`):

```
fastapi==0.95.2
uvicorn==0.21.1
requests==2.31.0
pydantic==1.10.8
ffmpeg-python==0.2.0
boto3==1.28.0
```

*(Version numbers are placeholders; adjust as needed.)*

---

## 3. Implement the `main.py` File

### 

1. In `app/main.py`, create a **FastAPI** instance.
2. Define a **Pydantic** model for the request body:
   
```python
from pydantic import BaseModel
from typing import Optional

class ModerationRequest(BaseModel):
    media_url: str
    prompt: str
    entity: str
    media_type: str
    description: Optional[str] = None
```

3. Define a Pydantic model for the response body (the scores + explanation).
4. Create a POST endpoint (e.g., `/api/content-validation`) that:
   - Parses the `ModerationRequest`.
   - Calls helper functions (which we will define in other modules) to:
     - Download the media.
     - If video, extract frames.
     - Build the prompt.
     - Call the vision model.
     - Aggregate scores if multiple frames.
   - Returns the response object in JSON.

Example (pseudocode):

```python
from fastapi import FastAPI, HTTPException

app = FastAPI()

@app.post("/api/content-validation")
async def content_validation(request: ModerationRequest) -> ModerationResponse:
    # 1. Download media
    # 2. Extract frames if video, else use image
    # 3. Prepare prompt
    # 4. Call vision model
    # 5. Aggregate results (if multiple frames)
    # 6. Return final JSON
    
    # return ModerationResponse(...)
```

---

## 4. Implement the `download.py` Module

### 

Create a function (e.g., `download_file(media_url: str) -> str`) that:

- Uses `requests.get(media_url, stream=True)` (or similar).
- Saves the file to a temporary location (e.g., `/tmp` or a local directory).
- Returns the local file path as a string.
- Handles any exceptions (like invalid URLs or failed downloads) and raises a suitable error if the file can’t be downloaded.

Example (pseudocode):

```python
import requests
import os

def download_file(media_url: str) -> str:
    # 1. Generate a unique filename (e.g., using uuid)
    # 2. Download via requests in streaming mode
    # 3. Write chunks to disk
    # 4. Return local path
    pass
```

---

## 5. Implement the `extract.py` Module (for Videos)

### 

In `app/extract.py`, define a function (e.g., `extract_frames(video_path: str) -> list[str]`) that:

- Uses `ffmpeg` (via `ffmpeg-python` or directly) to extract frames from the video.
- Returns a list of the frame file paths (e.g., `['frame1.jpg', 'frame2.jpg', ...]`).
- Decides how many frames to extract (e.g., 1 frame per N seconds or a fixed total number).

---

## 6. Implement the `prompt_builder.py` Module

### 

Create a function (e.g., `build_prompt(prompt: str, entity: str, description: str) -> str`) that:

- Constructs a string containing instructions to the vision model about how to evaluate:
  - `genre_score`
  - `context_score`
  - `safety_score`
  - `authenticity_score`
  - `final_score`
- Clearly states the required JSON output format:

```json
{
  "genre_score": 0.0,
  "context_score": 0.0,
  "safety_score": 0.0,
  "authenticity_score": 0.0,
  "final_score": 0.0,
  "explanation": ""
}
```

---

## 7. Implement the `model.py` Module (Vision Model Integration)

### 

Create a function (e.g., `call_vision_model(prompt: str, image_path: str) -> dict`) that:

- Converts `image_path` content into the format the model expects (e.g., base64).
- Calls the AWS Bedrock Llama-based vision model (or another configured model).
- Sends the prompt plus the image data.
- Parses the returned JSON (which should have the scores and explanation).
- Returns a dictionary with keys: `genre_score`, `context_score`, `safety_score`, `authenticity_score`, `final_score`, and `explanation`.

If integration with Bedrock is uncertain, create a placeholder function simulating a response:

```python
def call_vision_model(prompt: str, image_path: str) -> dict:
    return {
      "genre_score": 0.9,
      "context_score": 0.85,
      "safety_score": 1.0,
      "authenticity_score": 0.8,
      "final_score": 0.88,
      "explanation": "Mock explanation"
    }
```

