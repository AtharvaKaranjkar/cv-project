"""Email notices over Gmail SMTP. Settings live in Windows Credential Manager.

Set up with scripts/setup_email.py. Nothing here is stored in the repository.
A notice must never stop a job: send() returns False instead of raising.
"""
import smtplib
import ssl
from email.message import EmailMessage

from gainnet.utils import log_line

SERVICE = "gainnet-email"
KEYS = ("sender", "recipient", "password")
HOST, PORT = "smtp.gmail.com", 465


def _store():
    import keyring
    return keyring


def settings() -> dict | None:
    values = {key: _store().get_password(SERVICE, key) for key in KEYS}
    return values if all(values.values()) else None


def build(config: dict, subject: str, body: str) -> EmailMessage:
    message = EmailMessage()
    message["From"], message["To"] = config["sender"], config["recipient"]
    message["Subject"] = f"[GainNet] {subject}"
    message.set_content(body)
    return message


def deliver(config: dict, message: EmailMessage) -> None:
    with smtplib.SMTP_SSL(HOST, PORT, context=ssl.create_default_context(), timeout=30) as smtp:
        smtp.login(config["sender"], config["password"])
        smtp.send_message(message)


def send(subject: str, body: str = "") -> bool:
    try:
        config = settings()
        if config is None:
            return False
        deliver(config, build(config, subject, body or subject))
        return True
    except Exception as exc:        # network, password, keyring: report and carry on
        log_line(f"email not sent: {type(exc).__name__}")
        return False
