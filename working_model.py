import os
import boto3
import json
from botocore.config import Config

def test_base_functionality():
    """Test the base functionality using the exact code from image_test.py"""
    # ---------- Configuration ----------
    config = Config(region_name=os.getenv("BEDROCK_REGION", "us-east-2"))
    bedrock_runtime = boto3.client("bedrock-runtime", config=config)
    MODEL_ID = "us.meta.llama3-2-11b-instruct-v1:0"

    # Use the exact same image and prompt that worked in image_test.py
    prompt = "Describe the contents of the image and any context you can infer."
    image_path = "D:\\Froker\\AI Validation\\Screenshot 2024-11-14 162250.png"
    image_format = "png"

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
                        "format": image_format,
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
        response = bedrock_runtime.converse(
            modelId=MODEL_ID,
            messages=messages,
            inferenceConfig={
                "maxTokens": 4096,
                "temperature": 0.0,
                "topP": 0.1
            }
        )
        
        # ---------- Parse and print the model's output ----------
        model_output = response["output"]["message"]["content"][0]["text"]
        print("Model response:")
        print(model_output)
        return True

    except Exception as e:
        print(f"An error occurred while invoking the model: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_base_functionality()
    print(f"\nTest {'succeeded' if success else 'failed'}") 