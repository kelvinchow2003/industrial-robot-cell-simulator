"""Pull PNG frames out of a track_eval video: track_frames.py <video.mp4> <t0> <t1> [step] -> <video>_t<time>.png"""
import sys

import av

path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
step = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
nxt = t0
with av.open(path) as c:
    for fr in c.decode(video=0):
        t = float(fr.pts * fr.time_base)
        if t + 1e-6 >= nxt and t <= t1:
            out = f"{path[:-4]}_t{t:.2f}.png"
            fr.to_image().save(out)
            print(out)
            nxt += step
