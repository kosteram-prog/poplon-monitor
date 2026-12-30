"""Uruchamia aplikację po HTTPS w sieci lokalnej, żeby telefon miał GPS i tryb bez zasięgu na stronie /teren.

Przeglądarki dają dostęp do GPS i service workera tylko stronom HTTPS (albo localhost). Skrypt:
  1. tworzy certyfikat dla adresów komputera w sieci (certyfikat/ — przy pierwszym uruchomieniu albo zmianie IP),
     biblioteką cryptography, a bez niej programem openssl (np. z Git for Windows),
  2. odmawia startu bez OPERATOR_API_KEY w .env (inaczej każdy w tej sieci mógłby zapisywać i usuwać dane),
     chyba że uruchomisz z --bez-klucza,
  3. startuje uvicorn na 0.0.0.0:8443 i wypisuje adres dla telefonu.
Na telefonie przy pierwszym wejściu przeglądarka ostrzeże o nieznanym certyfikacie (jest własny, nie z urzędu
certyfikacji) — trzeba go zaakceptować. Windows może zapytać o zgodę zapory dla Pythona: zezwól w sieci prywatnej.
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
CERT_DIR = os.path.join(HERE, "certyfikat")
CERT, KEY = os.path.join(CERT_DIR, "cert.pem"), os.path.join(CERT_DIR, "key.pem")
OPENSSL_CANDIDATES = ("openssl", r"C:\Program Files\Git\usr\bin\openssl.exe", r"C:\Program Files\Git\mingw64\bin\openssl.exe")


def lan_ips() -> list:
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 80))                # nic nie wysyła; tylko wybór interfejsu
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def _san_ok(ips: list) -> bool:
    if not (os.path.exists(CERT) and os.path.exists(KEY)):
        return False
    stamp = os.path.join(CERT_DIR, "adresy.txt")
    return os.path.exists(stamp) and open(stamp, encoding="utf-8").read().split() == ips


def make_cert(ips: list):
    os.makedirs(CERT_DIR, exist_ok=True)
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "poplon-monitor lokalnie")])
        san = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ["127.0.0.1", *ips]]
        now = datetime.now(timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1))
                .not_valid_after(now + timedelta(days=825))
                .add_extension(x509.SubjectAlternativeName(san), critical=False).sign(key, hashes.SHA256()))
        with open(KEY, "wb") as fh:
            fh.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                       serialization.NoEncryption()))
        with open(CERT, "wb") as fh:
            fh.write(cert.public_bytes(serialization.Encoding.PEM))
    except ImportError:
        exe = next((c for c in OPENSSL_CANDIDATES if (os.path.isabs(c) and os.path.exists(c)) or shutil.which(c)), None)
        if not exe:
            sys.exit("Brak biblioteki cryptography i programu openssl. Zainstaluj: pip install cryptography")
        san = ",".join(["DNS:localhost", "IP:127.0.0.1"] + [f"IP:{i}" for i in ips])
        subprocess.run([shutil.which(exe) or exe, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-keyout", KEY, "-out", CERT, "-subj", "/CN=poplon-monitor lokalnie", "-addext",
                        f"subjectAltName={san}"], check=True, capture_output=True)
    with open(os.path.join(CERT_DIR, "adresy.txt"), "w", encoding="utf-8") as fh:
        fh.write(" ".join(ips))


def has_operator_key() -> bool:
    if os.environ.get("OPERATOR_API_KEY"):
        return True
    p = os.path.join(HERE, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            k, _, v = line.strip().partition("=")
            if k.strip() == "OPERATOR_API_KEY" and v.strip().strip('"'):
                return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--bez-klucza", action="store_true", help="start bez OPERATOR_API_KEY (niezalecane)")
    a = ap.parse_args()
    if not has_operator_key() and not a.bez_klucza:
        sys.exit("Ustaw OPERATOR_API_KEY w pliku .env (dowolne długie hasło), bo aplikacja będzie widoczna w całej "
                 "sieci. Ten sam klucz wpiszesz raz na telefonie, gdy strona o niego poprosi.")
    ips = lan_ips()
    if not _san_ok(ips):
        make_cert(ips)
    print("\n  Na telefonie (ta sama sieć Wi-Fi):")
    for ip in ips or ["<adres komputera>"]:
        print(f"    https://{ip}:{a.port}/teren")
    print("  Przy pierwszym wejściu zaakceptuj ostrzeżenie o certyfikacie.\n")
    import uvicorn
    os.chdir(HERE)
    uvicorn.run("app:app", host="0.0.0.0", port=a.port, ssl_keyfile=KEY, ssl_certfile=CERT)


if __name__ == "__main__":
    main()
