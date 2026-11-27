from gainnet import notify

CONFIG = {"sender": "a@example.com", "recipient": "b@example.com", "password": "x"}


def test_send_without_settings_does_nothing(monkeypatch):
    monkeypatch.setattr(notify, "settings", lambda: None)
    monkeypatch.setattr(notify, "deliver", lambda *a: (_ for _ in ()).throw(AssertionError()))
    assert notify.send("subject") is False


def test_send_builds_message_and_never_raises(monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "settings", lambda: CONFIG)
    monkeypatch.setattr(notify, "deliver", lambda config, message: sent.append(message))
    assert notify.send("stage pilot finished") is True
    assert sent[0]["To"] == "b@example.com" and sent[0]["Subject"].startswith("[GainNet]")

    def fail(*_):
        raise OSError("no network")

    monkeypatch.setattr(notify, "deliver", fail)
    assert notify.send("subject") is False
