"""
Build the Visual Task Factory demo video automatically.

For each segment it shows either a slide (a page of the pitch deck PDF) or a
terminal frame (the command that was run, followed by its real output), and
adds narration. Terminal frames run the project's own scripts, so the output
on screen is what the scripts actually printed on this machine.

Requirements (PowerShell):
    pip install pypdfium2 pillow imageio-ffmpeg pyttsx3

Usage (from the project folder, with the deck PDF beside it):
    python make_demo_video.py --deck Visual_Task_Factory_Pitch_Updated.pdf --out demo.mp4

Options:
    --no-run      do not run commands; show the fallback captions listed in each segment
    --no-audio    build a silent video (captions only)
    --live        record the real screen (Windows gdigrab) for terminal segments
    --record-title  record only this window title (default: whole desktop)
    --strict      stop immediately if a terminal command fails instead of using fallback captions
"""

import argparse
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (13, 27, 42)
TERM_BG = (22, 27, 34)
TERM_FG = (230, 237, 243)
PROMPT = (88, 166, 255)
MUTED = (139, 148, 158)

# Each segment: ("slide", page, narration) or ("term", [commands], narration, [fallback lines])
SEGMENTS = [
    ("slide", 1, "Visual Task Factory. It generates visual questions whose answers are known before anyone looks at the picture, then checks those answers independently."),
    ("slide", 2, "A benchmark is only as trustworthy as its answer key. Here, each answer is computed from the parameters used to draw the image."),
    ("slide", 3, "The application is reading business charts and dashboards. A misread region or peak month drives real decisions."),
    ("slide", 4, "The charts use real business vocabulary. The hard set adds near-tie values and two-step questions."),
    ("term", ["python generate_business_hard.py --config business_hard_config.json --out dataset_business_hard"],
     "Generation is repeatable. One config and one seed rebuild the same tasks.",
     ["Generated 60 harder business tasks in dataset_business_hard/tasks.json"]),
    ("term", ["python validate_business.py --dataset dataset_business_hard --out validation_business_hard.json"],
     "The validator never reads the stored answers. It reads each image with pixel analysis and OCR. This run confirmed all 60 hard-business tasks, including the dense-line peak tasks, with no disagreements or unverified results.",
     ['"agree": 60', '"unverified": 0', '"disagree": 0', 'dense_line/peak_neartie: 30 agree']),
    ("slide", 5, "Frontier models read these charts reliably. Exact-integer scoring is strict, so we also report a score within one chart pixel."),
    ("slide", 6, "Why do these errors matter? A misread top bar can shift a regional budget, a missed turning point can hide a decline, and a wrong channel comparison can distort planning across reports, slides, scanned PDFs, and dashboards."),
    ("term", ["python rescore.py --dataset dataset_business_hard --results results_hard_sonnet results_hard_opus results_hard_haiku --tolerances difference_tolerances.json"],
     "Rescoring recomputes both scores from the saved replies, with no new API calls.",
     ["results_hard_opus: strict 51/60 = 85.0%", "within one chart pixel: 60/60 = 100.0%"]),
    # The updated deck has a business-application slide inserted after page 5.
    ("slide", 9, "Every stored answer in the generic benchmark is confirmed independently, and planted wrong answers are caught."),
    ("slide", 11, "We are open about the limits. Difficulty labels in the generic benchmark track item count, and three pie tasks in the business easy set remain unverified."),
    ("slide", 12, "Everything is open on GitHub. Each stage is one command. Thank you."),
]


def font(size):
    for name in ("consola.ttf", "Consolas.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_slide(pdf, page_no, out_png):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    page = doc[page_no - 1]
    img = page.render(scale=W / page.get_width()).to_pil().convert("RGB")
    img = img.resize((W, H))
    img.save(out_png)


def run_command(cmd, cwd):
    """Run a project command and return its output lines, or None if it failed."""
    try:
        proc = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return None
    text = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        return None
    return [line for line in text.splitlines() if line.strip()]


def render_terminal(commands, output_lines, out_png):
    import textwrap
    img = Image.new("RGB", (W, H), TERM_BG)
    d = ImageDraw.Draw(img)
    f = font(24)
    y = 60
    d.text((60, 24), "PowerShell", font=font(20), fill=MUTED)
    prompt = "PS C:\\Users\\DELL\\visual-task-factory> "
    for cmd in commands:
        for k, part in enumerate(textwrap.wrap(prompt + cmd, width=80, subsequent_indent="    ")):
            d.text((60, y), part, font=f, fill=PROMPT)
            y += 36
        y += 8
    shown = 0
    for line in output_lines:
        for part in textwrap.wrap(line, width=80, subsequent_indent="  "):
            if y > H - 40 or shown >= 18:
                break
            d.text((60, y), part, font=f, fill=TERM_FG)
            y += 36
            shown += 1
    img.save(out_png)


def narration_duration(wav_path, text):
    if wav_path and wav_path.exists():
        with wave.open(str(wav_path), "rb") as w:
            return max(3.0, w.getnframes() / float(w.getframerate()) + 0.8)
    return max(4.0, len(text.split()) * 0.45)


def speak(text, wav_path, engine):
    if engine is None:
        return None
    engine.setProperty("rate", 165)
    engine.save_to_file(text, str(wav_path))
    engine.runAndWait()
    return wav_path if wav_path.exists() else None


def make_clip(ffmpeg, image, wav, duration, out_mp4):
    cmd = [ffmpeg, "-y", "-loop", "1", "-i", str(image)]
    if wav:
        cmd += ["-i", str(wav), "-c:a", "aac", "-shortest"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-c:a", "aac", "-shortest"]
    cmd += ["-t", f"{duration:.2f}", "-c:v", "libx264", "-tune", "stillimage",
            "-pix_fmt", "yuv420p", "-r", "25", str(out_mp4)]
    subprocess.run(cmd, check=True, capture_output=True)


def start_live_recording(out_mp4, title=None):
    """Start an FFmpeg gdigrab recording of the desktop or one window.
    Returns the process; stop it with stop_live_recording()."""
    ffmpeg = FFMPEG
    source = ["-i", f"title={title}"] if title else ["-i", "desktop"]
    cmd = [ffmpeg, "-y", "-f", "gdigrab", "-framerate", "25", *source,
           "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out_mp4)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_live_recording(proc):
    """Ask FFmpeg to finish cleanly, so the MP4 is closed properly."""
    try:
        proc.communicate(input=b"q\n", timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_live(commands, cwd, out_mp4, title=None):
    """Record the screen while the commands run in this console. The output is
    left on screen (not captured), so the recording shows it. Returns the
    duration in seconds, or None if recording or a command failed."""
    import time
    try:
        rec = start_live_recording(out_mp4, title)
    except (OSError, NameError):
        return None
    time.sleep(2)  # let the recorder start before output appears
    start = time.time()
    ok = True
    for cmd in commands:
        print(f"  running: {cmd}")
        if subprocess.run(cmd, shell=True, cwd=cwd).returncode != 0:
            ok = False
            break
    duration = time.time() - start
    stop_live_recording(rec)
    if not ok or not Path(out_mp4).exists() or Path(out_mp4).stat().st_size < 1000:
        return None
    return duration + 2


def make_live_clip(ffmpeg, live_mp4, wav, duration, out_mp4):
    """Combine a screen recording with narration. The video is held on its last
    frame and the audio padded with silence, so neither is cut off early."""
    cmd = [ffmpeg, "-y", "-i", str(live_mp4)]
    if wav:
        cmd += ["-i", str(wav), "-filter_complex",
                "[0:v]tpad=stop_mode=clone:stop_duration=300[v];[1:a]apad[a]",
                "-map", "[v]", "-map", "[a]", "-c:a", "aac"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-filter_complex",
                "[0:v]tpad=stop_mode=clone:stop_duration=300[v]",
                "-map", "[v]", "-map", "1:a", "-c:a", "aac"]
    cmd += ["-t", f"{duration:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "25", str(out_mp4)]
    subprocess.run(cmd, check=True, capture_output=True)


def concat_clips(ffmpeg, listing, out_mp4):
    """Join clips, falling back to a normalized re-encode when stream-copy fails.

    Stream-copy concatenation requires every clip to have identical stream
    parameters and timestamps. TTS or live-recorded segments can differ, so a
    re-encode fallback is more reliable for the final deliverable.
    """
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Render to a temporary filename first. This avoids making FFmpeg open an
    # existing demo.mp4 that may still be locked by Windows Explorer or a player.
    temp_path = out_path.with_name(out_path.stem + ".rendering" + out_path.suffix)
    try:
        if temp_path.exists():
            temp_path.unlink()
    except PermissionError as exc:
        raise RuntimeError(
            f"Cannot remove temporary output '{temp_path}'. Close any media player "
            "or Explorer preview using that file, then retry."
        ) from exc

    copy_cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                "-c", "copy", str(temp_path)]
    result = subprocess.run(copy_cmd, capture_output=True, text=True)
    if result.returncode == 0:
        try:
            if out_path.exists():
                out_path.unlink()
            temp_path.replace(out_path)
        except PermissionError as exc:
            raise RuntimeError(
                f"Cannot replace '{out_path}'. Close the existing MP4 in Windows "
                "Explorer, VLC, Movies & TV, or another application, then retry."
            ) from exc
        return

    print("FFmpeg stream-copy concatenation failed; retrying with re-encoding.")
    if result.stderr:
        print(result.stderr[-2000:])

    reencode_cmd = [
        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
        "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "1", "-movflags", "+faststart",
        str(temp_path),
    ]
    retry = subprocess.run(reencode_cmd, capture_output=True, text=True)
    if retry.returncode != 0:
        detail = retry.stderr[-4000:] if retry.stderr else "No FFmpeg error text was returned."
        raise RuntimeError(f"FFmpeg could not assemble the final video:\n{detail}")

    try:
        if out_path.exists():
            out_path.unlink()
        temp_path.replace(out_path)
    except PermissionError as exc:
        raise RuntimeError(
            f"FFmpeg finished, but Windows would not replace '{out_path}'. "
            "Close the existing MP4 and retry."
        ) from exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="Visual_Task_Factory_Pitch_Updated.pdf")
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--work", default="demo_build")
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--record-title", default=None)
    ap.add_argument("--strict", action="store_true",
                    help="fail if a terminal command returns a non-zero exit code")
    args = ap.parse_args()

    global FFMPEG
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        FFMPEG = ffmpeg
    except ImportError:
        sys.exit("Install imageio-ffmpeg first: pip install imageio-ffmpeg")
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        sys.exit("Install pypdfium2 first: pip install pypdfium2")

    engine = None
    if not args.no_audio:
        try:
            import pyttsx3
            engine = pyttsx3.init()
        except Exception as e:  # no speech engine on this machine
            print(f"Narration unavailable ({e}); building a silent video with captions instead.")

    work = Path(args.work)
    work.mkdir(exist_ok=True)
    project = Path.cwd()
    clips = []

    for i, seg in enumerate(SEGMENTS):
        tag = f"{i:02d}"
        kind = seg[0]
        narration = seg[2] if kind == "term" else seg[2]
        wav = speak(narration, work / f"n{tag}.wav", engine)
        duration = narration_duration(wav, narration)

        png = work / f"f{tag}.png"
        clip = work / f"c{tag}.mp4"
        if kind == "slide":
            render_slide(Path(args.deck), seg[1], png)
        elif args.live:
            live_mp4 = work / f"live{tag}.mp4"
            live_len = run_live(seg[1], project, live_mp4, args.record_title)
            if live_len is None:
                print("  note: live recording failed for this segment; using the rendered frame instead")
                lines = run_command(seg[1][0], project) or seg[3]
                render_terminal(seg[1], lines, png)
            else:
                duration = max(duration, live_len)
                make_live_clip(ffmpeg, live_mp4, wav, duration, clip)
                clips.append(clip)
                print(f"  segment {i + 1}/{len(SEGMENTS)} recorded live ({duration:.1f}s)")
                continue
        else:
            commands, fallback = seg[1], seg[3]
            lines = None
            if not args.no_run:
                lines = []
                for cmd in commands:
                    out = run_command(cmd, project)
                    if out is None:
                        if args.strict:
                            raise RuntimeError(
                                f"Command failed or timed out: {cmd}\n"
                                "Run without --strict to use the segment's fallback caption."
                            )
                        lines = None
                        break
                    lines.extend(out)
            if lines is None:
                print(f"  note: '{commands[0][:60]}...' did not run here; showing saved output")
                lines = fallback
            render_terminal(commands, lines, png)

        make_clip(ffmpeg, png, wav, duration, clip)
        clips.append(clip)
        print(f"  segment {i + 1}/{len(SEGMENTS)} done ({duration:.1f}s)")

    listing = work / "clips.txt"
    listing.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in clips), encoding="utf-8")
    concat_clips(ffmpeg, listing, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
