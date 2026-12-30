"""בונה את סרטון הפתיחה מהמקור.

python build.py prepare        מחלץ פריימים מהצילומים ומכין את קטעי הנהג והדוושה (פעם אחת)
python build.py frames 201 480 מצייר פריימים בודדים אל options/V לבדיקה מהירה
python build.py                הכול: הכנה אם צריך, קול, ציור מלא, וקובץ opening.mp4 בתיקייה הזאת

צריך: Node 20 ומעלה, FFmpeg עם libx264, ו-pip install opencv-python-headless numpy scipy
"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "options" / "shots"
# הסדר קובע: 0 אביב, 1 עומר, 2 טל, 3 נועם, כמו ב-options/V/edit.json
ORIGINALS = ["20261223_151546", "20261223_151618_1", "20261223_151659", "20261223_151814"]


def run(*cmd, cwd=HERE):
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def prepare():
    frames = HERE / "frames"
    frames.mkdir(exist_ok=True)
    for i, name in enumerate(ORIGINALS):
        run("ffmpeg", "-y", "-loglevel", "error", "-i", HERE / "originals" / f"{name}.mp4",
            "-vf", "fps=30,scale=720:1280", "-q:v", "2", "-start_number", "0", frames / f"{i}-%03d.jpg")
    run(sys.executable, "prep.py", cwd=SHOTS)
    run(sys.executable, "onepedal.py", cwd=SHOTS)


def main():
    args = sys.argv[1:]
    if not (HERE / "node_modules").exists():
        run("npm.cmd" if sys.platform == "win32" else "npm", "install")
    if args[:1] == ["prepare"] or not (HERE / "frames").exists() or not (SHOTS / "p" / "151.jpg").exists():
        prepare()
    if args[:1] == ["prepare"]:
        return
    if args[:1] == ["frames"]:
        return run("node", "options/full.cjs", *args)
    run(sys.executable, "options/full-audio.py")
    master = HERE / "options" / "full-master.mp4"
    run("node", "options/full.cjs", master)
    run("ffmpeg", "-y", "-loglevel", "error", "-i", master, "-i", HERE / "options" / "V" / "full.wav",
        "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", HERE / "opening.mp4")


main()
