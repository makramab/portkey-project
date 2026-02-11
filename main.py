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

VIDEO_PATH = "part11.mp4"
CHUNK_DURATION = 5  # Duration of each chunk in seconds
OVERLAP_DURATION = 0  # Overlap between consecutive chunks in seconds
TEST_MODE = False  # When True, only process the first chunk
MAX_CHUNKS = 6  # Max chunks to process when TEST_MODE is False (None = all chunks)

# CSV output settings
WRITE_CSV = True  # When True, write results to CSV file
CSV_OUTPUT_BASE = "analysis_results"  # Base name for CSV output (timestamp will be appended)

# FFmpeg configuration
FFMPEG_BIN = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Microsoft",
    "WinGet",
    "Packages",
    "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe",
    "ffmpeg-8.0.1-full_build",
    "bin",
)
FFMPEG_PATH = os.path.join(FFMPEG_BIN, "ffmpeg.exe")
FFPROBE_PATH = os.path.join(FFMPEG_BIN, "ffprobe.exe")

# Fallback to PATH if full paths don't exist
if not os.path.exists(FFMPEG_PATH):
    FFMPEG_PATH = "ffmpeg"
if not os.path.exists(FFPROBE_PATH):
    FFPROBE_PATH = "ffprobe"

# =============================================================================
# Initialize Portkey client
# =============================================================================

# Portkey acts as an AI gateway, routing requests to various LLM providers.
# Here we're using it to access Vertex AI's Gemini model.
#
# IMPORTANT: You must be connected to NYU VPN to access this gateway.
# The AI gateway is only accessible from within NYU's network.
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
        FFPROBE_PATH,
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
            FFMPEG_PATH,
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
            "Your job is to classify each clip as a sidewalk segment or a road crossing, then "
            "extract environment attributes relevant to pedestrian stress modeling. "
            "Rely ONLY on visible cues. Never infer from context such as neighborhood type, "
            "culture, or business presence. Your output MUST be a valid JSON object "
            "following the schema exactly, with no additional text."
        ),
    }

    # User message with video and analysis instructions
    user_prompt = (
        "Analyze this video clip. If conditions change during the clip, report the "
        "PREDOMINANT condition throughout.\n\n"
        "STEP 1 — Classify the scene type:\n"
        "IMPORTANT: If the camera crosses a road or intersection at ANY point during "
        "the clip — even briefly — classify the entire clip as \"crossing\".\n"
        '- "crossing": The camera crosses a road or intersection at any point in the clip '
        "(on a crosswalk, stepping onto the road, in the middle of a road, or at a "
        "curb/intersection waiting to cross).\n"
        '- "sidewalk": The camera is on a sidewalk or footpath for the ENTIRE clip '
        "(no road crossing occurs at any moment).\n"
        '- "other": Indoor scene, close-up of people/objects, non-urban environment, '
        "aerial view, or any scene that is neither a sidewalk nor a crossing.\n\n"
        'If scene_type is "other", set all condition fields to null '
        "and provide only a description.\n\n"
        '--- If scene_type is "crossing", analyze these (all boolean): ---\n\n'
        "1. clear_visibility\n"
        "TRUE if the pedestrian has a clear line of sight to oncoming traffic in both "
        "directions. FALSE if parked cars, trucks, construction, or other obstacles "
        "block the view.\n\n"
        "2. fast_vehicles\n"
        "TRUE if vehicles near the crossing are moving at a noticeably high speed. "
        "FALSE if vehicles are slow, stopped, or no vehicles are visible.\n\n"
        "3. multi_lane\n"
        "TRUE if the road being crossed has more than one lane in any direction. "
        "FALSE if it is a single-lane road.\n\n"
        "4. two_way_traffic\n"
        "TRUE if traffic flows in both directions on the road being crossed. "
        "FALSE if it is a one-way street.\n\n"
        "5. other_pedestrians\n"
        "TRUE if other pedestrians are also crossing the road at the same time. "
        "FALSE if the camera holder is crossing alone.\n\n"
        '--- If scene_type is "sidewalk", analyze these: ---\n\n'
        "1. sunlight_exposure\n"
        "Classify the sunlight hitting the sidewalk.\n"
        '- "high": Direct, harsh sunlight with strong shadows and no shade cover.\n'
        '- "moderate": Partial shade or filtered sunlight (e.g., scattered tree cover, '
        "intermittent building shadows).\n"
        '- "low": Full shade — the sidewalk is mostly or entirely shaded by buildings, '
        "awnings, scaffolding, or dense tree canopy.\n\n"
        "2. odor_exposure\n"
        "Estimate odor exposure based on visible sources ONLY.\n"
        '- "none": No visible odor sources on or near the sidewalk.\n'
        '- "low": Minor sources visible — small drains, weeds, a distant food cart, '
        "a closed trash bin.\n"
        '- "high": Major odor sources visible — loose trash or bags NOT inside a bin, '
        "overflowing dumpster, garbage truck, visible smoke or exhaust.\n\n"
        "3. crowdedness\n"
        "Count pedestrians near the camera on the sidewalk. Ignore people far in the "
        "background.\n"
        '- "empty": No other pedestrians nearby.\n'
        '- "sparse": 1-3 people in the immediate area.\n'
        '- "moderate": 4-8 people; the sidewalk feels occupied but passable.\n'
        '- "crowded": 9+ people; movement is restricted or requires weaving.\n\n'
        "--- Always provide: ---\n"
        "description: A brief (1-3 sentence) summary of what is visible in the clip.\n\n"
        "Return ONLY the appropriate JSON object:\n\n"
        'For "crossing":\n'
        "{\n"
        '  "scene_type": "crossing",\n'
        '  "description": "...",\n'
        '  "clear_visibility": true or false,\n'
        '  "fast_vehicles": true or false,\n'
        '  "multi_lane": true or false,\n'
        '  "two_way_traffic": true or false,\n'
        '  "other_pedestrians": true or false\n'
        "}\n\n"
        'For "sidewalk":\n'
        "{\n"
        '  "scene_type": "sidewalk",\n'
        '  "description": "...",\n'
        '  "sunlight_exposure": "high|moderate|low",\n'
        '  "odor_exposure": "none|low|high",\n'
        '  "crowdedness": "empty|sparse|moderate|crowded"\n'
        "}\n\n"
        'For "other":\n'
        "{\n"
        '  "scene_type": "other",\n'
        '  "description": "..."\n'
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
            scene_type = analysis.get("scene_type", "N/A")
            print(f"  Scene Type:        {scene_type}")
            print(f"  Description:       {analysis.get('description', 'N/A')}")

            if scene_type == "crossing":
                print(f"  Clear Visibility:  {analysis.get('clear_visibility', 'N/A')}")
                print(f"  Fast Vehicles:     {analysis.get('fast_vehicles', 'N/A')}")
                print(f"  Multi-Lane:        {analysis.get('multi_lane', 'N/A')}")
                print(f"  Two-Way Traffic:   {analysis.get('two_way_traffic', 'N/A')}")
                print(f"  Other Pedestrians: {analysis.get('other_pedestrians', 'N/A')}")
            elif scene_type == "sidewalk":
                print(f"  Sunlight Exposure: {analysis.get('sunlight_exposure', 'N/A')}")
                print(f"  Odor Exposure:     {analysis.get('odor_exposure', 'N/A')}")
                print(f"  Crowdedness:       {analysis.get('crowdedness', 'N/A')}")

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

        # Define CSV columns — includes fields for both scene types
        csv_columns = [
            "chunk",
            "timestamp",
            "scene_type",
            "description",
            # crossing fields
            "clear_visibility",
            "fast_vehicles",
            "multi_lane",
            "two_way_traffic",
            "other_pedestrians",
            # sidewalk fields
            "sunlight_exposure",
            "odor_exposure",
            "crowdedness",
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
                        "scene_type": "PARSE_ERROR",
                        "description": analysis.get("raw_response", "N/A"),
                    }
                else:
                    scene_type = analysis.get("scene_type", "")
                    row = {
                        "chunk": result["chunk"],
                        "timestamp": result["timestamp"],
                        "scene_type": scene_type,
                        "description": analysis.get("description", ""),
                    }

                    if scene_type == "crossing":
                        row["clear_visibility"] = analysis.get("clear_visibility", "")
                        row["fast_vehicles"] = analysis.get("fast_vehicles", "")
                        row["multi_lane"] = analysis.get("multi_lane", "")
                        row["two_way_traffic"] = analysis.get("two_way_traffic", "")
                        row["other_pedestrians"] = analysis.get("other_pedestrians", "")
                    elif scene_type == "sidewalk":
                        row["sunlight_exposure"] = analysis.get("sunlight_exposure", "")
                        row["odor_exposure"] = analysis.get("odor_exposure", "")
                        row["crowdedness"] = analysis.get("crowdedness", "")

                writer.writerow(row)

        print(f"CSV file written successfully: {csv_output_path}")
