"""Декодирование на месте, без HTTP-запросов."""
import ipaddress
from urllib.parse import urlsplit

import zxingcpp
from PIL import Image


def describe_payload(text: str) -> dict:
    item = {"text": text, "domain": None, "signals": []}
    try:
        url = urlsplit(text.strip())
        if url.scheme not in {"http", "https"} or not url.hostname:
            return item
        domain = url.hostname.rstrip(".")
        item["domain"] = domain
        if url.scheme == "http":
            item["signals"].append("Незашифрованный HTTP")
        if url.username is not None:
            item["signals"].append("Перед доменом указаны данные пользователя")
        if any(label.startswith("xn--") for label in domain.split(".")):
            item["signals"].append("Домен в кодировке Punycode")
        try:
            ipaddress.ip_address(domain)
        except ValueError:
            pass
        else:
            item["signals"].append("Вместо домена указан IP-адрес")
    except ValueError:
        item["signals"].append("Некорректный адрес")
    return item


def decode_qr(image: Image.Image) -> list[dict]:
    gray = image.convert("L")
    gray.thumbnail((2048, 2048))
    codes = zxingcpp.read_barcodes(gray, formats=zxingcpp.BarcodeFormat.QRCode)
    return [describe_payload(code.text) for code in codes if code.valid]
