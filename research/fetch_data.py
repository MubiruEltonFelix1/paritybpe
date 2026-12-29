"""Download the openly published SALT v1.1 archive, pinned to the experiment revision."""
import argparse, urllib.request
from pathlib import Path
REV="a58f054ee111500bb52bd7b033ecb07d1a79f12c"
p=argparse.ArgumentParser();p.add_argument("destination",type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=True)
for split in ["train","dev","test"]:
    url=f"https://raw.githubusercontent.com/SunbirdAI/salt-data-archive/{REV}/v1.1/salt-{split}-v1.1.jsonl"
    with urllib.request.urlopen(url) as r:(a.destination/f"{split}.jsonl").write_bytes(r.read())
(a.destination/"archive-revision.txt").write_text(REV+"\n")
