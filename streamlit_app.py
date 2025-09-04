import streamlit as st
import pandas as pd
import subprocess
import requests
import time
import os
import sys
import boto3
import json
from botocore.config import Config
import logging
import cv2
import numpy as np
from PIL import Image
import io
import tempfile
from urllib.parse import urlparse

# Add logging configuration at the top
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def start_api_server():
    """Start the FastAPI server in a separate process"""
    try:
        logger.info("Starting API server...")
        
        # Start the API server
        process = subprocess.Popen(
            ["uvicorn", "app.main:app", "--reload"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,  # Use text mode for output
            bufsize=1,  # Line buffered
            universal_newlines=True
        )
        
        # Function to read process output
        def log_output(pipe, log_fn):
            for line in pipe:
                log_fn(line.strip())
        
        # Start threads to handle output
        import threading
        stdout_thread = threading.Thread(
            target=log_output,
            args=(process.stdout, logger.info),
            daemon=True
        )
        stderr_thread = threading.Thread(
            target=log_output,
            args=(process.stderr, logger.error),
            daemon=True
        )
        stdout_thread.start()
        stderr_thread.start()
        
        # Wait and verify server is running
        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                # Check if process is still running
                if process.poll() is not None:
                    error_msg = f"API server process terminated with code {process.returncode}"
                    logger.error(error_msg)
                    raise Exception(error_msg)
                
                # Try to connect to the server
                response = requests.get("http://localhost:8000/health")
                if response.status_code == 200:
                    logger.info("API server started successfully!")
                    return process
                
            except requests.ConnectionError:
                if attempt < max_attempts - 1:
                    logger.info(f"Waiting for API server to start (attempt {attempt + 1}/{max_attempts})...")
                    time.sleep(2)
                else:
                    error_msg = "Failed to connect to API server after maximum attempts"
                    logger.error(error_msg)
                    process.terminate()
                    raise Exception(error_msg)
            except Exception as e:
                error_msg = f"Error starting API server: {str(e)}"
                logger.error(error_msg)
                process.terminate()
                raise Exception(error_msg)
        
        return process
        
    except Exception as e:
        error_msg = f"Failed to start API server: {str(e)}"
        logger.error(error_msg)
        st.error(error_msg)
        return None

def validate_csv_headers(df):
    """Validate if the CSV has the required headers"""
    required_headers = [
        'createdChallengeID',
        'submittedChallengeID',
        'createdStatus',
        'submittedStatus',
        'createdMediaType',
        'submittedMediaType',
        'createdUrl',
        'submittedUrl',
        'submittedVideoUrl',
        'createdVideoUrl',
        'submittedEntity',
        'createdEntity',
        'submittedPrompt',
        'createdPrompt'
    ]
    missing_headers = [header for header in required_headers if header not in df.columns]
    return len(missing_headers) == 0, missing_headers

def process_content(row):
    """Process a single row of content through the API"""
    try:
        logger.info(f"\n{'='*50}")
        logger.info(f"Starting processing for challenge {row['submittedChallengeID']}")
        
        # Create a container for the processing details
        st.write(f"### Processing Challenge {row['submittedChallengeID']}")
        
        # Determine if it's a video or image content
        media_type = row["submittedMediaType"]
        url = row["submittedUrl"] if pd.isna(row["submittedVideoUrl"]) else row["submittedVideoUrl"]
        
        logger.info(f"Media Type: {media_type}")
        logger.debug(f"URL: {url}")
        logger.info(f"Entity: {row.get('submittedEntity', 'Unknown')}")
        
        # Display request details in a clean layout
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Media Type:**", media_type)
            st.write("**Entity:**", row.get('submittedEntity', 'Unknown'))
            st.write("**URL:**")
            st.text(url)
        
        # Prepare the request payload
        logger.info("Preparing API payload...")
        
        # Get the prompt from CSV
        user_prompt = row.get('submittedPrompt', 'Describe the contents of this media.')
        entity_type = row.get('submittedEntity', 'General')
        description = row.get('submittedDescription', None)  # Get description from CSV
        if pd.isna(description):  # Convert NaN to None
            description = None
        
        payload = {
            "media_url": url,
            "media_type": media_type,
            "prompt": user_prompt,
            "entity": entity_type,
            "description": description  # Add description to payload
        }
        
        logger.debug(f"Full payload: {json.dumps(payload, indent=2)}")
        
        with col2:
            st.write("**API Request Payload:**")
            st.json(payload)

        # Make the API call with increased timeout for video processing
        logger.info("Sending request to API...")
        try:
            logger.debug("Attempting API connection...")
            response = requests.post(
                "http://localhost:8000/validate",
                json=payload,
                timeout=300  # Increased timeout to 5 minutes for video processing
            )
            logger.info(f"API Response received. Status Code: {response.status_code}")
            logger.debug(f"Response headers: {response.headers}")
            
            # Handle non-200 responses more gracefully
            if response.status_code != 200:
                error_msg = f"API Error: {response.status_code}"
                try:
                    error_details = response.json()
                    error_msg = f"{error_msg} - {error_details.get('detail', 'No detail provided')}"
                except:
                    error_msg = f"{error_msg} - {response.text}"
                logger.error(error_msg)
                raise Exception(error_msg)
            
            logger.debug(f"Raw response: {response.text}")
            
        except requests.Timeout:
            error_msg = "API request timed out after 5 minutes - video processing may be taking longer than expected"
            logger.error(error_msg)
            raise Exception(error_msg)
        except requests.ConnectionError as e:
            error_msg = f"Connection error: {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise Exception(f"Failed to connect to API server: {str(e)}")
        except requests.RequestException as e:
            error_msg = f"API request failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise
        
        # Display API response
        st.write("### API Response")
        st.write(f"Status Code: {response.status_code}")
        
        try:
            response_json = response.json()
            st.json(response_json)
            logger.info(f"API Response: {json.dumps(response_json, indent=2)}")
        except json.JSONDecodeError as e:
            error_msg = f"Failed to parse JSON response: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Raw response: {response.text}")
            st.error("Failed to parse API response")
            st.text(response.text)
        except Exception as e:
            error_msg = f"Error processing response: {str(e)}"
            logger.error(error_msg, exc_info=True)
            st.error(f"Error: {error_msg}")
        
        if response.status_code == 200:
            result = response.json()
            logger.info("Successfully processed response")
            
            return {
                'challengeID': row['submittedChallengeID'],
                'mediaType': media_type,
                'status': row['submittedStatus'],
                'prompt': user_prompt,
                'entity': entity_type,
                'media_url': url,
                'explanation': result.get('explanation', ''),
                'verdict': result.get('verdict', 'Unknown'),
                'genre_score': result.get('genre_score', 0),
                'context_score': result.get('context_score', 0),
                'safety_score': result.get('safety_score', 0),
                'creativity_score': result.get('creativity_score', 0),
                'final_score': result.get('final_score', 0),
                'error': None
            }
        else:
            error_msg = f"API Error: {response.status_code}"
            logger.error(error_msg)
            logger.error(f"Response content: {response.text}")
            return {
                'challengeID': row['submittedChallengeID'],
                'mediaType': media_type,
                'status': row['submittedStatus'],
                'prompt': user_prompt,
                'entity': entity_type,
                'media_url': url,
                'explanation': None,
                'verdict': None,
                'genre_score': None,
                'context_score': None,
                'safety_score': None,
                'creativity_score': None,
                'final_score': None,
                'error': error_msg
            }
    except Exception as e:
        error_msg = str(e)
        logger.exception(f"Exception while processing challenge {row['submittedChallengeID']}")
        return {
            'challengeID': row['submittedChallengeID'],
            'mediaType': media_type,
            'status': row['submittedStatus'],
            'prompt': user_prompt,
            'entity': entity_type,
            'media_url': url,
            'explanation': None,
            'verdict': None,
            'genre_score': None,
            'context_score': None,
            'safety_score': None,
            'creativity_score': None,
            'final_score': None,
            'error': error_msg
        }

def download_video(url):
    """Download video from URL to a temporary file"""
    response = requests.get(url)
    if response.status_code == 200:
        suffix = os.path.splitext(urlparse(url).path)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(response.content)
            return tmp_file.name
    return None

def extract_video_frames(video_path, num_frames=9):
    """Extract key frames from video and arrange them in a grid"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate frame indices to extract
    frame_indices = np.linspace(0, total_frames-1, num_frames, dtype=int)
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    
    cap.release()
    
    if not frames:
        return None
    
    # Resize frames to a consistent size
    target_size = (224, 224)  # Standard size for many vision models
    frames_resized = [cv2.resize(f, target_size) for f in frames]
    
    # Create a 3x3 grid
    grid_size = int(np.ceil(np.sqrt(num_frames)))
    grid = np.zeros((grid_size * target_size[0], grid_size * target_size[1], 3), dtype=np.uint8)
    
    for idx, frame in enumerate(frames_resized):
        i, j = idx // grid_size, idx % grid_size
        grid[i*target_size[0]:(i+1)*target_size[0], 
             j*target_size[1]:(j+1)*target_size[1]] = frame
    
    return Image.fromarray(grid)

def process_video_for_model(url):
    """Process video URL into a frame grid for model analysis"""
    try:
        # Download video
        video_path = download_video(url)
        if not video_path:
            return None, "Failed to download video"
        
        # Extract and arrange frames
        frame_grid = extract_video_frames(video_path)
        
        # Clean up
        os.unlink(video_path)
        
        if frame_grid is None:
            return None, "Failed to extract frames"
        
        # Convert to bytes
        img_byte_arr = io.BytesIO()
        frame_grid.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()
        
        return img_byte_arr, None
    except Exception as e:
        return None, str(e)

def main():
    st.set_page_config(layout="wide")  # Make the UI wider for better log visibility
    st.title("Content Validation Testing UI")
    
    # Start API server when the app loads
    if 'api_server' not in st.session_state:
        st.session_state.api_server = start_api_server()
        
    # Check if API server is running
    if st.session_state.api_server:
        if st.session_state.api_server.poll() is not None:
            st.error(f"API server process terminated with code {st.session_state.api_server.returncode}")
            # Try to restart the server
            st.session_state.api_server = start_api_server()
        else:
            st.success("API Server is running!")
    else:
        st.error("API Server failed to start. Please check the logs for details.")
        if st.button("Retry Starting API Server"):
            st.session_state.api_server = start_api_server()
    
    # Add CSS for text wrapping and better display
    st.markdown("""
        <style>
        .streamlit-expanderHeader {
            white-space: normal !important;
            overflow-wrap: break-word !important;
        }
        .stDataFrame {
            width: 100%;
        }
        .row-widget.stButton {
            width: 100%;
        }
        </style>
    """, unsafe_allow_html=True)

    # CSV Upload Section
    st.header("Upload Test Data")
    st.markdown("""
    ### Expected CSV Headers:
    - `createdChallengeID`: ID of the created challenge
    - `submittedChallengeID`: ID of the submitted challenge
    - `createdStatus`: Status of the created challenge
    - `submittedStatus`: Status of the submitted challenge
    - `createdMediaType`: Media type of created content
    - `submittedMediaType`: Media type of submitted content
    - `createdUrl`: URL of created content
    - `submittedUrl`: URL of submitted content
    - `submittedVideoUrl`: URL for submitted video (if applicable)
    - `createdVideoUrl`: URL for created video (if applicable)
    - `submittedEntity`: Entity type of submitted content
    - `createdEntity`: Entity type of created content
    - `submittedPrompt`: Prompt for submitted content
    - `createdPrompt`: Prompt for created content
    """)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Validate headers
            headers_valid, missing_headers = validate_csv_headers(df)
            
            if not headers_valid:
                st.error(f"Missing required headers: {', '.join(missing_headers)}")
                return
            
            st.success("CSV file loaded successfully!")
            
            # Show original data
            st.subheader("Original Data")
            st.dataframe(df)
            
            if st.button("Process Content"):
                st.info("Processing content... Please wait.")
                
                # Process each row
                results = []
                progress_bar = st.progress(0)
                
                for idx, row in df.iterrows():
                    progress = (idx + 1) / len(df)
                    progress_bar.progress(progress)
                    
                    result = process_content(row)
                    results.append(result)
                
                # Create results dataframe
                results_df = pd.DataFrame(results)
                
                # Format the results
                st.subheader("Validation Results")
                
                if not results_df.empty:
                    # First show media previews in a grid
                    st.write("### Media Content")
                    
                    # Create rows of 3 items each
                    items_per_row = 3
                    for i in range(0, len(results_df), items_per_row):
                        cols = st.columns(items_per_row)
                        for j, col in enumerate(cols):
                            if i + j < len(results_df):
                                row = results_df.iloc[i + j]
                                with col:
                                    # Create a container for better spacing
                                    with st.container():
                                        st.write(f"**Challenge ID**: {row['challengeID']}")
                                        
                                        if 'video' in row['mediaType'].lower():
                                            st.video(row['media_url'])
                                        else:
                                            st.image(row['media_url'])
                                        
                                        # Display prompt and entity in a scrollable container
                                        with st.expander("Show Details", expanded=False):
                                            st.write(f"**Prompt**: {row['prompt']}")
                                            st.write(f"**Entity**: {row['entity']}")
                                        
                                        # Show verdict and final score
                                        verdict_color = "green" if row['verdict'] == 'Pass' else "red"
                                        st.markdown(f"**Verdict**: :{verdict_color}[{row['verdict']}]")
                                        st.markdown(f"**Final Score**: {row['final_score']*100:.1f}%")
                    
                    st.markdown("---")  # Add a separator
                    
                    # Split the display into three columns for details
                    col1, col2, col3 = st.columns([2, 2, 1])
                    
                    with col1:
                        st.write("### Content Details")
                        details_df = results_df[[
                            'challengeID', 
                            'mediaType',
                            'prompt',
                            'entity',
                            'verdict'
                        ]].copy()
                        # Add color coding for verdict
                        details_df['verdict'] = details_df['verdict'].apply(
                            lambda x: '✅ Pass' if x == 'Pass' else '❌ Fail' if x == 'Fail' else '❓ Unknown'
                        )
                        st.dataframe(details_df, use_container_width=True)
                    
                    with col2:
                        st.write("### Validation Explanation")
                        explanations_df = results_df[[
                            'challengeID',
                            'explanation',
                            'error'
                        ]].copy()
                        # Create a more readable explanation display
                        for _, row in explanations_df.iterrows():
                            with st.expander(f"Challenge {row['challengeID']}", expanded=False):
                                if pd.notna(row['explanation']):
                                    st.write(row['explanation'])
                                if pd.notna(row['error']):
                                    st.error(row['error'])
                    
                    with col3:
                        st.write("### Scores")
                        scores_df = results_df[[
                            'challengeID',
                            'genre_score',
                            'context_score',
                            'safety_score',
                            'creativity_score',
                            'final_score'
                        ]].copy()
                        
                        # Format scores to percentage with color coding
                        def format_score(x):
                            if pd.isna(x):
                                return "N/A"
                            percentage = x * 100
                            if percentage >= 80:
                                return f"🟢 {percentage:.1f}%"
                            elif percentage >= 60:
                                return f"🟡 {percentage:.1f}%"
                            else:
                                return f"🔴 {percentage:.1f}%"
                        
                        score_columns = [
                            'genre_score', 'context_score', 
                            'safety_score', 'creativity_score', 
                            'final_score'
                        ]
                        for col in score_columns:
                            scores_df[col] = scores_df[col].apply(format_score)
                        
                        st.dataframe(scores_df, use_container_width=True)
                    
                    # Add a summary section
                    st.write("### Summary Statistics")
                    summary_cols = st.columns(5)
                    
                    with summary_cols[0]:
                        total = len(results_df)
                        passed = len(results_df[results_df['verdict'] == 'Pass'])
                        st.metric("Total Processed", total)
                        st.metric("Pass Rate", f"{(passed/total*100):.1f}%" if total > 0 else "N/A")
                    
                    for idx, score_col in enumerate(['genre_score', 'context_score', 'safety_score', 'creativity_score'], 1):
                        with summary_cols[idx]:
                            avg_score = results_df[score_col].mean()
                            st.metric(
                                score_col.replace('_', ' ').title(),
                                f"{avg_score*100:.1f}%" if pd.notnull(avg_score) else "N/A"
                            )
                    
                    # Option to download results
                    st.write("### Download Results")
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="Download Complete Results CSV",
                        data=csv,
                        file_name="validation_results.csv",
                        mime="text/csv"
                    )
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

if __name__ == "__main__":
    main() 