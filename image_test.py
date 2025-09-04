import os
import boto3
import json
from botocore.config import Config

# ---------- Configuration ----------
# Replace with your desired AWS Region for Bedrock
config = Config(region_name=os.getenv("BEDROCK_REGION", "us-east-2"))

bedrock_runtime = boto3.client("bedrock-runtime", config=config)

# Replace with the correct Llama Vision model ID in Bedrock
# Example: "us.meta.llama3-2-11b-instruct-v1:0" or "us.meta.llama3-2-90b-instruct-v1:0"
MODEL_ID = "us.meta.llama3-2-11b-instruct-v1:0"

# Set your prompt and image path
prompt = "Describe the contents of the image and any context you can infer."
image_path = "D:\Froker\AI Validation\Screenshot 2024-11-14 162250.png"  # e.g., "test_image.jpg"
image_format = "png"  # e.g., "jpg", "png"

# ---------- Read the image as raw bytes ----------
try:
    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()
except FileNotFoundError:
    raise ValueError(f"Image file not found at {image_path}")

# ---------- Construct the messages object ----------
messages = [
    {
        "role": "user",
        "content": [
            {
                "text": prompt
            },
            {
                "image": {
                    "format": image_format,  # e.g., "jpg"
                    "source": {
                        "bytes": image_bytes
                    }
                }
            }
        ]
    }
]

# ---------- Invoke the Bedrock Converse API ----------
try:
    print("Sending request to Bedrock Converse API...")
    #print(messages)
    response = bedrock_runtime.converse(
        modelId=MODEL_ID,
        messages=messages,  # Not wrapped in another list
        inferenceConfig={
            "maxTokens": 4096,
            "temperature": 0.0,
            "topP": 0.1
        },
    )
    
    # ---------- Parse and print the model’s output ----------
    # The response structure may vary; adjust indices/keys if needed
    model_output = response["output"]["message"]["content"][0]["text"]
    print("Model response:")
    print(model_output)

except Exception as e:
    print(f"An error occurred while invoking the model: {str(e)}")


