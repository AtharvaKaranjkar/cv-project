"""Send one notice by hand: python scripts/notify.py "subject" ["body"]."""
import sys

from gainnet.notify import send

if __name__ == "__main__":
    ok = send(*sys.argv[1:3])
    print("sent" if ok else "not sent (not set up, or sending failed)")
    sys.exit(0 if ok else 1)
