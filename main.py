from portkey_ai import Portkey
import base64
import tempfile
import os
import subprocess
import json
import csv
from datetime import datetime

# =============================================================================
# Configuration
# =============================================================================

VIDEO_PATH = "part10.mp4"
CHUNK_DURATION = 5  # Duration of each chunk in seconds
OVERLAP_DURATION = 1  # Overlap between consecutive chunks in seconds
TEST_MODE = False  # When True, only process the first chunk
MAX_CHUNKS = 5  # Max chunks to process when TEST_MODE is False (None = all chunks)

# CSV output settings
WRITE_CSV = True  # When True, write results to CSV file
CSV_OUTPUT_BASE = "analysis_results"  # Base name for CSV output (timestamp will be appended)

# =============================================================================
# Initialize Portkey client
# =============================================================================

# Portkey acts as an AI gateway, routing requests to various LLM providers.
# Here we're using it to access Vertex AI's Gemini model.
portkey = Portkey(
    base_url="https://ai-gateway.apps.cloud.rt.nyu.edu/v1",
    api_key="EqDE0l/W5eWkXWHHo8wS+DKvOHXv",
)


def get_video_duration(video_path):
    """
    Get the duration of a video file using ffprobe.

    Args:
        video_path: Path to the video file

    Returns:
        Duration in seconds as a float
    """
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def create_video_chunks(video_path, chunk_duration, overlap_duration):
    """
    Split a video into overlapping chunks using ffmpeg.

    Uses stream copy (-c copy) for fast, lossless extraction when possible.

    Args:
        video_path: Path to the input video file
        chunk_duration: Length of each chunk in seconds
        overlap_duration: Overlap between consecutive chunks in seconds

    Returns:
        List of tuples containing (start_time, end_time, chunk_path)
    """
    total_duration = get_video_duration(video_path)

    chunks = []
    start_time = 0

    # Calculate chunk boundaries with overlap
    # Each chunk starts (chunk_duration - overlap_duration) seconds after the previous one
    step = chunk_duration - overlap_duration

    while start_time < total_duration:
        end_time = min(start_time + chunk_duration, total_duration)
        duration = end_time - start_time

        # Create a temporary file for this chunk
        temp_file = tempfile.NamedTemporaryFile(
            suffix=".mp4", delete=False, prefix=f"chunk_{start_time:.1f}_"
        )
        temp_path = temp_file.name
        temp_file.close()

        # Use ffmpeg to extract the chunk
        # -ss before -i for fast seeking, -t for duration
        # -c copy for stream copy (fast, no re-encoding)
        # -avoid_negative_ts make_zero helps with timestamp issues
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output file
            "-ss",
            str(start_time),  # Seek to start time
            "-i",
            video_path,  # Input file
            "-t",
            str(duration),  # Duration of chunk
            "-c",
            "copy",  # Stream copy (no re-encoding)
            "-avoid_negative_ts",
            "make_zero",
            "-loglevel",
            "error",  # Only show errors
            temp_path,
        ]

        subprocess.run(cmd, check=True)
        chunks.append((start_time, end_time, temp_path))

        start_time += step

    return chunks


def encode_video_to_base64(video_path):
    """
    Read a video file and encode it as a base64 data URI.

    Args:
        video_path: Path to the video file

    Returns:
        Base64-encoded data URI string suitable for API requests
    """
    with open(video_path, "rb") as video_file:
        video_bytes = video_file.read()

    base64_video = base64.b64encode(video_bytes).decode("utf-8")
    return f"data:video/mp4;base64,{base64_video}"


def analyze_video_chunk(video_uri, start_time, end_time):
    """
    Send a video chunk to Gemini for analysis via Portkey.

    Analyzes sidewalk-level urban conditions from the video clip.

    Args:
        video_uri: Base64-encoded data URI of the video chunk
        start_time: Start timestamp of this chunk in the original video
        end_time: End timestamp of this chunk in the original video

    Returns:
        Tuple of (response_content, completion) where completion contains usage and headers
    """
    # System message to set the model's behavior
    system_message = {
        "role": "system",
        "content": (
            "You are an urban-environment analysis model that processes street-level video clips. "
            "Your job is to extract sidewalk-level conditions from video footage. "
            "Rely ONLY on visible cues. Never infer from context such as neighborhood type, "
            "culture, or business presence. Your output MUST be a valid JSON object "
            "following the schema exactly, with no additional text."
        ),
    }

    # User message with video and analysis instructions
    user_prompt = (
        "Analyze this video clip and extract conditions about the sidewalk segment "
        "visible in the scene. If conditions change during the clip, report the "
        "PREDOMINANT condition throughout.\n\n"
        "FIRST, determine if this is a valid sidewalk/street-level scene:\n"
        "- Set is_sidewalk_scene to TRUE if the video shows an outdoor urban street or "
        "sidewalk environment at ground level.\n"
        "- Set is_sidewalk_scene to FALSE if the video shows: indoor scenes, close-ups of "
        "people/animals/objects, non-urban environments (nature, rural areas), aerial or "
        "elevated views, or any scene without a visible sidewalk or street.\n\n"
        'If is_sidewalk_scene is FALSE, set all condition fields to "not_applicable" '
        "but still provide a description of what IS visible in the video.\n\n"
        "If is_sidewalk_scene is TRUE, analyze the following:\n\n"
        "1. Odor Level (visible cues only)\n"
        "Look for trash bags, dumpsters, leaking fluids, sewer grates, stagnant "
        "water, food carts with smoke, or other visual indicators.\n"
        'Options: "none", "mild", "noticeable", "strong"\n\n'
        "2. Sunlight Exposure (sidewalk only)\n"
        "Classify the sidewalk lighting using shadows and shading structures.\n"
        'Options: "direct_sunlight", "partial_shade", "full_shade"\n\n'
        "3. Crowdedness Level (close-distance people only)\n"
        "Consider people walking, standing, or sitting on the sidewalk or public "
        "space near the camera. Ignore far-background pedestrians. Note if people "
        "enter or exit the frame during the clip.\n"
        'Options: "empty", "sparse", "moderate", "crowded", "very_crowded"\n\n'
        "4. Description\n"
        "Provide a brief description (1-3 sentences) of what happens in the video clip.\n\n"
        "Return ONLY this JSON object:\n"
        "{\n"
        '  "is_sidewalk_scene": true or false,\n'
        '  "description": "Brief description of the video content",\n'
        '  "odor_level": "none|mild|noticeable|strong|not_applicable",\n'
        '  "sunlight_exposure": "direct_sunlight|partial_shade|full_shade|not_applicable",\n'
        '  "crowdedness_level": "empty|sparse|moderate|crowded|very_crowded|not_applicable"\n'
        "}"
    )

    user_message = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": video_uri}},
            {"type": "text", "text": user_prompt},
        ],
    }

    # Send request to Gemini via Portkey
    completion = portkey.chat.completions.create(
        model="@vertexai/gemini-3-pro-preview",
        messages=[system_message, user_message],
    )

    return completion.choices[0].message.content, completion


def format_timestamp(seconds):
    """Convert seconds to MM:SS format."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


# =============================================================================
# Main execution
# =============================================================================

if __name__ == "__main__":
    print(f"Processing video: {VIDEO_PATH}")
    print(f"Chunk duration: {CHUNK_DURATION}s with {OVERLAP_DURATION}s overlap")
    print("-" * 60)

    # Split the video into overlapping chunks
    chunks = create_video_chunks(VIDEO_PATH, CHUNK_DURATION, OVERLAP_DURATION)
    print(f"Created {len(chunks)} chunks")

    # Determine how many chunks to process
    if TEST_MODE:
        chunks_to_process = chunks[:1]
        print("TEST MODE: Only processing first chunk")
    elif MAX_CHUNKS is not None and MAX_CHUNKS < len(chunks):
        chunks_to_process = chunks[:MAX_CHUNKS]
        print(f"Processing {MAX_CHUNKS} of {len(chunks)} chunks (MAX_CHUNKS limit)")
    else:
        chunks_to_process = chunks
        print(f"Processing all {len(chunks)} chunks")

    print("-" * 60)

    # Process each chunk and collect results
    results = []

    # Track total token usage across all chunks
    total_input_tokens = 0
    total_output_tokens = 0
    total_reasoning_tokens = 0

    try:
        for i, (start_time, end_time, chunk_path) in enumerate(chunks_to_process):
            timestamp_range = (
                f"{format_timestamp(start_time)} - {format_timestamp(end_time)}"
            )
            print(
                f"\nAnalyzing chunk {i + 1}/{len(chunks_to_process)} [{timestamp_range}]..."
            )

            # Encode the chunk to base64
            video_uri = encode_video_to_base64(chunk_path)

            # Send to Gemini for analysis
            response_content, completion = analyze_video_chunk(
                video_uri, start_time, end_time
            )

            # Extract token usage
            if completion.usage:
                input_tokens = completion.usage.prompt_tokens or 0
                output_tokens = completion.usage.completion_tokens or 0
                reasoning_tokens = 0
                if completion.usage.completion_tokens_details:
                    reasoning_tokens = (
                        completion.usage.completion_tokens_details.reasoning_tokens or 0
                    )

                # Accumulate totals
                total_input_tokens += input_tokens
                total_output_tokens += output_tokens
                total_reasoning_tokens += reasoning_tokens

                # Print token usage for this chunk
                print(
                    f"  Tokens - Input: {input_tokens}, Output: {output_tokens}, Total: {input_tokens + output_tokens}"
                )
                if reasoning_tokens > 0:
                    print(
                        f"           (includes {reasoning_tokens} reasoning tokens in output)"
                    )

            # Parse the JSON response
            try:
                # Handle potential markdown code blocks in response
                content = response_content.strip()
                if content.startswith("```json"):
                    content = content[7:]
                if content.startswith("```"):
                    content = content[3:]
                if content.endswith("```"):
                    content = content[:-3]
                analysis = json.loads(content.strip())
            except json.JSONDecodeError:
                # If parsing fails, store raw response
                analysis = {"raw_response": response_content, "parse_error": True}

            results.append(
                {"chunk": i + 1, "timestamp": timestamp_range, "analysis": analysis}
            )

    finally:
        # Clean up temporary files
        for _, _, chunk_path in chunks:
            if os.path.exists(chunk_path):
                os.remove(chunk_path)

    # Print results with timestamps
    print("\n" + "=" * 60)
    print("ANALYSIS RESULTS")
    print("=" * 60)

    for result in results:
        print(f"\n[{result['timestamp']}] Chunk {result['chunk']}:")
        analysis = result["analysis"]

        if analysis.get("parse_error"):
            print("  (Failed to parse JSON response)")
            print(f"  Raw: {analysis.get('raw_response', 'N/A')}")
        else:
            is_sidewalk = analysis.get("is_sidewalk_scene", "N/A")
            print(f"  Is Sidewalk Scene: {is_sidewalk}")
            print(f"  Description:       {analysis.get('description', 'N/A')}")
            print(f"  Odor Level:        {analysis.get('odor_level', 'N/A')}")
            print(f"  Sunlight Exposure: {analysis.get('sunlight_exposure', 'N/A')}")
            print(f"  Crowdedness Level: {analysis.get('crowdedness_level', 'N/A')}")

        print("-" * 60)

    # Print token usage summary
    print("\n" + "=" * 60)
    print("TOKEN USAGE SUMMARY")
    print("=" * 60)
    print(f"  Input tokens:     {total_input_tokens:,}")
    print(f"  Output tokens:    {total_output_tokens:,}")
    print(f"  Total tokens:     {total_input_tokens + total_output_tokens:,}")
    if total_reasoning_tokens > 0:
        print(f"  (Reasoning:       {total_reasoning_tokens:,})")
    print("=" * 60)

    # Write results to CSV if enabled
    if WRITE_CSV and results:
        # Generate CSV filename with timestamp suffix
        timestamp_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_output_path = f"{CSV_OUTPUT_BASE}_{timestamp_suffix}.csv"
        print(f"\nWriting results to {csv_output_path}...")

        # Define CSV columns
        csv_columns = [
            "chunk",
            "timestamp",
            "is_sidewalk_scene",
            "description",
            "odor_level",
            "sunlight_exposure",
            "crowdedness_level",
        ]

        with open(csv_output_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=csv_columns)
            writer.writeheader()

            for result in results:
                analysis = result["analysis"]

                # Handle parse errors gracefully
                if analysis.get("parse_error"):
                    row = {
                        "chunk": result["chunk"],
                        "timestamp": result["timestamp"],
                        "is_sidewalk_scene": "PARSE_ERROR",
                        "description": analysis.get("raw_response", "N/A"),
                        "odor_level": "PARSE_ERROR",
                        "sunlight_exposure": "PARSE_ERROR",
                        "crowdedness_level": "PARSE_ERROR",
                    }
                else:
                    row = {
                        "chunk": result["chunk"],
                        "timestamp": result["timestamp"],
                        "is_sidewalk_scene": analysis.get("is_sidewalk_scene", ""),
                        "description": analysis.get("description", ""),
                        "odor_level": analysis.get("odor_level", ""),
                        "sunlight_exposure": analysis.get("sunlight_exposure", ""),
                        "crowdedness_level": analysis.get("crowdedness_level", ""),
                    }

                writer.writerow(row)

        print(f"CSV file written successfully: {csv_output_path}")
