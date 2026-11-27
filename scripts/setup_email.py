"""Set up, test or remove email notices. Run in your own PowerShell window.

    python scripts/setup_email.py            # asks for addresses and an app password
    python scripts/setup_email.py --remove   # deletes them from this PC

The password is a Gmail "app password" (needs 2-Step Verification), not your
normal password.
"""
import argparse
import getpass

import keyring

from gainnet import notify


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    if args.remove:
        for key in notify.KEYS:
            if keyring.get_password(notify.SERVICE, key) is not None:
                keyring.delete_password(notify.SERVICE, key)
        print("Removed. Also revoke the app password in your Google account.")
        return
    sender = input("Send FROM (Gmail address): ").strip()
    recipient = input("Send TO (address that receives notices): ").strip()
    password = getpass.getpass("App password (hidden while typing): ").replace(" ", "")
    config = {"sender": sender, "recipient": recipient, "password": password}
    notify.deliver(config, notify.build(config, "test", "Email notices are working."))
    for key, value in config.items():       # saved only after the test succeeded
        keyring.set_password(notify.SERVICE, key, value)
    print(f"Test email sent to {recipient}. Settings saved on this PC.")


if __name__ == "__main__":
    main()
