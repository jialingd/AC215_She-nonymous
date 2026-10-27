"""Check which identity reaches the data bucket and what it may do, through the same code the stages use
(rp_common.remote). No key file is needed: credentials come from Application Default Credentials (ADC).

    just check-gcs               # expect read + write (your own login, or trainer-sa)
    just check-gcs --read-only   # expect read OK and write DENIED (api-sa)

What it does, in a throw-away local cache:
  1. read:  pulls trends/LATEST from the bucket (a listing + download)
  2. write: uploads _healthcheck/<random>.txt, reads it back into a second cache, then deletes it
Exit code 0 = the account has exactly the expected access.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import uuid
from pathlib import Path

from rp_common import remote


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--read-only", action="store_true", help="expect writes to be denied (e.g. api-sa)")
    args = ap.parse_args()

    if not remote.bucket_url().startswith("gs://"):
        print("DATA_BUCKET must be a gs:// bucket (set it in .env)")
        return 2
    print(f"bucket:      {remote.bucket_url()}")
    print(f"credentials: {remote.describe_credentials()}")
    ok = True

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 1) read
        try:
            sid = remote.pull_latest("trends", root=root)
            print(f"read   OK      trends/LATEST -> {sid or '(no trends snapshot yet)'}")
        except Exception as e:  # noqa: BLE001 - report any failure, then decide
            print(f"read   FAIL    {type(e).__name__}: {e}")
            ok = False

        # 2) write
        rel = f"_healthcheck/{uuid.uuid4().hex[:12]}.txt"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("ok\n")
        try:
            remote.push(rel, root=root)
        except Exception as e:  # noqa: BLE001
            denied = type(e).__name__ == "Forbidden"  # not a 403 from getting the token
            if args.read_only and denied:
                print("write  DENIED  as expected for a read-only account")
            else:
                print(f"write  FAIL    {type(e).__name__}: {e}")
                ok = False
        else:
            store = remote._store()
            try:
                back = root / "readback"
                remote.pull(rel, root=back)
                assert (back / rel).read_text() == "ok\n", "read-back content differs"
                print(f"write  OK      {rel} uploaded and read back")
            finally:
                store.bucket.blob(store._name(rel)).delete()  # clean up the test object
            if args.read_only:
                print("write  UNEXPECTED: this account can write, but --read-only was expected")
                ok = False

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
