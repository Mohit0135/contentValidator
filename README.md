# FastAPI Content Validation Service

A FastAPI service that validates media content using AWS Bedrock's vision model.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure AWS credentials:
- Ensure you have AWS credentials configured either via environment variables or `~/.aws/credentials`
- The AWS user needs permissions to access Bedrock services

3. Configure environment variables:
- Copy `.env.example` to `.env`
- Update the values as needed

## Running the Service

Start the service with:
```bash
uvicorn app.main:app --reload
```

The API will be available at:
- API Endpoint: http://localhost:8000/api/content-validation
- API Documentation: http://localhost:8000/docs 