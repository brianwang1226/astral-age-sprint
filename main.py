"""Astral Age Sprint entrypoint (stdlib only).

make.fun runs this program in a sandbox with no network and only the
standard library. It copies the pre-made still sheet (keyframes.jpg,
taken from video.mp4 with the kit's exact ffmpeg commands) to
/output/entry.png and prints that path.
"""
import os
import shutil

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
print(out)
