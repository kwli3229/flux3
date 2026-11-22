"""Assemble available original Longtake clips, keeping picture and sound together."""
from dataclasses import dataclass
from pathlib import Path
import subprocess

from flux3.errors import ServerError
from flux3.source import SourceStore
from flux3.video_job_records import read_record


@dataclass
class Piece:
    path: Path
    start: int
    end: int


def chain_pieces(job_id):
    sources = SourceStore()
    seen = set()
    pieces = []
    following = None
    while job_id:
        if job_id in seen:
            raise ServerError('invalid job ancestry', status_code=409)
        seen.add(job_id)
        record = read_record(job_id)
        if not record:
            break  # No parent pointer survives this record.
        result = record['result']
        sid = result['source_id']
        try:
            manifest = sources.load(sid)
        except FileNotFoundError:
            if not pieces:
                raise ServerError('selected video unavailable', status_code=404)
            following = None  # Never apply a missing clip's join to its neighbours.
        else:
            end = result['frame_count']
            if following:
                overlap, cut = following
                end -= overlap - cut
                pieces[-1].start = cut
            pieces.append(Piece(sources.root / sid / manifest['output']['stored_name'], 0, end))
            overlap = result.get('overlap_frames', 0)
            following = overlap, result.get('cut_frames', overlap // 2)
        job_id = record.get('parent_job_id')
    if not pieces:
        raise ServerError('video job not found', status_code=404)
    return pieces[::-1]


def stitch(pieces, dest):
    args = ['ffmpeg', '-nostdin', '-v', 'error']
    filters, labels = [], []
    for i, piece in enumerate(pieces):
        args += ['-threads', '2', '-i', str(piece.path)]
        start, end = piece.start, piece.end
        if end <= start:
            raise ServerError('incompatible overlap lengths', status_code=409)
        filters += [f'[{i}:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS[v{i}]',
                    f'[{i}:a]atrim=start={start/24:.9f}:end={end/24:.9f},asetpts=PTS-STARTPTS[a{i}]']
        labels.append(f'[v{i}][a{i}]')
    filters.append(''.join(labels) + f'concat=n={len(pieces)}:v=1:a=1[v][a]')
    subprocess.run(args + ['-filter_complex', ';'.join(filters), '-map', '[v]', '-map', '[a]',
                            '-c:v', 'libx264', '-threads', '4', '-crf', '16', '-c:a', 'aac',
                            '-b:a', '192k', '-movflags', '+faststart', str(dest)], check=True)
