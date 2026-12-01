from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from loguru import logger as eval_logger


@lru_cache(maxsize=8)
def _presentation_timeline(path, mtime_ns, frame_count):
    """Look up the decoder's frame ordinals on the media presentation clock."""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        origin = Fraction(container.start_time or 0, av.time_base)
        time_base = stream.time_base
        # Video-MME ships AVC in MP4. Each AVC sample is an access unit.
        # Demuxing its PTS avoids a second pixel decode, including for B-frames.
        if "mp4" in container.format.name.split(",") and stream.codec_context.name == "h264":
            pts = [p.pts for p in container.demux(stream) if p.size and not p.is_discard]
            if len(pts) == frame_count and None not in pts:
                return sorted(pts), time_base, origin

    with av.open(path) as container:
        pts = [frame.pts for frame in container.decode(video=0)]
        if len(pts) != frame_count or None in pts:
            raise ValueError(f"Cannot align sampled subtitles with {frame_count} source frames in {path}")
        return pts, time_base, origin


def _render_track(track, path, info):
    if not track["cues"]:
        return track["prefix"] + "\n"
    if info is None:
        raise ValueError("Sampled subtitles require decoder frame metadata")
    times = sorted(_frame_times(path, info))
    lines = []
    for start, end, text in track["cues"]:
        first = bisect_left(times, start)
        if first < len(times) and times[first] < end:
            lines.append(text)
    eval_logger.debug(f"Sampled subtitles for {path}: {len(lines)} of {len(track['cues'])} cues at {len(times)} frames")
    return track["prefix"] + "\n".join(lines) + "\n"


def _frame_times(path, info):
    """Presentation times of the sampled frames, or index / fps when the timeline cannot be aligned."""
    try:
        pts, time_base, origin = _presentation_timeline(path, Path(path).stat().st_mtime_ns, info["total_num_frames"])
    except ValueError as error:
        fps = info.get("fps")
        if not fps:
            raise
        # One unusual file should not abort the whole run; uniform timing matches the reader's own fps estimate.
        eval_logger.warning(f"{error}; approximating sampled frame times as index / {float(fps):.3f} fps")
        return [int(i) / float(fps) for i in info["frames_indices"]]
    return [float(pts[int(i)] * time_base - origin) for i in info["frames_indices"]]


def insert_sampled_subtitles(batched_messages, video_metadata):
    """Insert cue text after its video, using the same frame indices sent to Qwen."""
    metadata = iter(video_metadata or [])
    for messages in batched_messages:
        for message in messages:
            content = message["content"]
            if not isinstance(content, list):
                continue
            # Metadata is flattened in message and content order by qwen-vl-utils.
            rendered = []
            for item in content:
                rendered.append(item)
                if item["type"] == "video":
                    info = next(metadata, None)
                    track = item.pop("subtitles", None)
                    if track is not None:
                        rendered.append({"type": "text", "text": _render_track(track, item["video"], info)})
            message["content"] = rendered
