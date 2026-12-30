"""Skrypt HTTPS dla telefonu: certyfikat z adresami sieci, blokada bez klucza operatora."""
import importlib.util
import os

import pytest

spec = importlib.util.spec_from_file_location("uruchom_https", os.path.join(os.path.dirname(__file__), "..", "uruchom_https.py"))
uh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uh)


def test_cert_has_lan_ip(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from cryptography import x509
    monkeypatch.setattr(uh, "CERT_DIR", str(tmp_path))
    monkeypatch.setattr(uh, "CERT", str(tmp_path / "cert.pem"))
    monkeypatch.setattr(uh, "KEY", str(tmp_path / "key.pem"))
    uh.make_cert(["192.168.1.23"])
    c = x509.load_pem_x509_certificate((tmp_path / "cert.pem").read_bytes())
    ips = [str(i) for i in c.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress)]
    assert "192.168.1.23" in ips and uh._san_ok(["192.168.1.23"]) and not uh._san_ok(["10.0.0.5"])


def test_requires_operator_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPERATOR_API_KEY", raising=False)
    monkeypatch.setattr(uh, "HERE", str(tmp_path))
    assert not uh.has_operator_key()
    (tmp_path / ".env").write_text('OPERATOR_API_KEY="abc123"\n', encoding="utf-8")
    assert uh.has_operator_key()
    monkeypatch.setattr("sys.argv", ["x"])
    (tmp_path / ".env").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        uh.main()
