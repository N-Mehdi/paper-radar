"""Every port published by docker compose listens on the loopback interface only."""

import re
from pathlib import Path

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"
PORT_ITEM = re.compile(r'^\s*-\s*"?([^"\s]+)"?\s*$')


def published_ports():
    ports = []
    inside = False
    indent = 0
    for line in COMPOSE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "ports:":
            inside = True
            indent = len(line) - len(line.lstrip())
            continue
        if inside:
            current = len(line) - len(line.lstrip())
            if stripped and current <= indent:
                inside = False
                continue
            match = PORT_ITEM.match(line)
            if match:
                ports.append(match.group(1))
    return ports


def test_published_ports_bind_to_loopback():
    ports = published_ports()
    assert len(ports) >= 6
    for port in ports:
        assert port.startswith("127.0.0.1:"), port
