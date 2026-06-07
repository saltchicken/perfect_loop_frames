import cv2
import imagehash
import argparse
import subprocess
from PIL import Image

def find_similar_frames(video_path, min_time_gap=2.0, similarity_threshold=3):
    """
    Scans a video for visually identical frames separated by a minimum time gap,
    optimizing for the tightest local match to prevent cutting mid-transition.
    
    :param video_path: Path to the MP4 file.
    :param min_time_gap: Minimum seconds between matching frames.
    :param similarity_threshold: Maximum Hamming distance to be considered "almost exact" (0-5 is ideal).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Handle edge case where video lacks FPS metadata
    if fps == 0 or fps != fps: 
        fps = 30.0
        
    min_frame_gap = int(fps * min_time_gap)

    print(f"Video loaded: {fps:.2f} FPS, {total_frames} total frames.")
    print("Extracting signatures... (This may take a moment depending on video length)")

    hashes = []
    frame_idx = 0

    # Step 1: Extract frames and calculate perceptual hashes
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert OpenCV's default BGR color space to RGB for Pillow
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        # phash (Perceptual Hash) is highly accurate for identifying identical structural scenes
        h = imagehash.phash(pil_image)
        hashes.append(h)

        if frame_idx > 0 and frame_idx % 1000 == 0:
            print(f"  ...processed {frame_idx}/{total_frames} frames")
            
        frame_idx += 1

    cap.release()
    print("Done extracting. Searching for optimal matches...\n")

    # Step 2: Compare hashes looking for the BEST local match
    matches = []
    num_hashes = len(hashes)
    
    # Keep track of the last matched target frame to prevent massive spam 
    last_matched_target = -1

    for i in range(num_hashes):
        # Only start checking frames that are at least 'min_time_gap' ahead
        start_j = i + min_frame_gap
        
        best_j = -1
        best_distance = float('inf')
        
        for j in range(start_j, num_hashes):
            # The '-' operator on ImageHash objects calculates the Hamming distance
            distance = hashes[i] - hashes[j]

            if distance <= similarity_threshold:
                # If this is a tighter match than we've seen so far, update our "best"
                if distance < best_distance:
                    best_distance = distance
                    best_j = j
                
                # If we hit a mathematically perfect match, we can't get better than 0.
                # Break the inner loop right now to save time.
                if distance == 0:
                    break
            else:
                # If we found a match previously, but now the frames are starting to look 
                # different again (meaning we've physically moved past the loop transition point),
                # we can break the loop and lock in whatever our best find was.
                # We wait half a second (fps / 2) before breaking to ensure we didn't just hit a 1-frame glitch.
                if best_j != -1 and (j - best_j) > (fps / 2):
                    break

        # If we successfully locked in a best match for frame 'i'
        if best_j != -1:
            # Basic debounce: If we just logged a match for frame J, skip logging it again
            # for 1 second's worth of frames to keep the output readable.
            if best_j > last_matched_target + int(fps): 
                time_i = i / fps
                time_j = best_j / fps
                
                print(f"Match! Frame {i:05d} ({time_i:05.2f}s) == Frame {best_j:05d} ({time_j:05.2f}s) | Difference: {best_distance}")
                matches.append((i, best_j, time_i, time_j, best_distance))
                
                last_matched_target = best_j

    print(f"\nTotal unique matching sequences found: {len(matches)}")
    return matches

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find visually similar frames in a video.")
    
    # Positional argument for the file path
    parser.add_argument("video_file", help="Path to the MP4 video file")
    
    # Optional arguments to tune the script on the fly
    parser.add_argument("--min-gap", type=float, default=2.0, 
                        help="Minimum seconds between matching frames (default: 2.0)")
    parser.add_argument("--threshold", type=int, default=2, 
                        help="Maximum Hamming distance for a match (default: 2)")

    args = parser.parse_args()
    
    # Run the function with parsed arguments
    found_matches = find_similar_frames(
        video_path=args.video_file, 
        min_time_gap=args.min_gap,
        similarity_threshold=args.threshold
    )
    
    # Step 3: Automatically extract the loops using FFmpeg
    if found_matches:
        print("\nStarting FFmpeg extraction for found loops...")
        for match in found_matches:
            start_frame = match[0]
            end_frame = match[1]
            
            # Generate a unique output filename for each loop
            output_filename = f"loop_{start_frame:05d}_to_{end_frame:05d}.mp4"
            
            # Construct the FFmpeg command as a list of arguments
            ffmpeg_command = [
                "ffmpeg",
                "-y",  # Overwrite output files automatically
                "-i", args.video_file,
                "-vf", f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS",
                "-fps_mode", "cfr",
                "-an",
                output_filename
            ]
            
            print(f"\nExtracting: {output_filename}")
            print(f"Command: {' '.join(ffmpeg_command)}")
            
            # Execute the command
            subprocess.run(ffmpeg_command)
            
        print("\nAll extractions complete!")
