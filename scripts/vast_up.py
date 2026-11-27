"""Rent the best-value GPU ($VAST_GPU, default RTX_5090) that fits the run, wait until SSH works, write .vast.env.

Ranks offers by DLPerf per $/h; an offer that does not reach `running` in time is destroyed
and the next one is tried."""

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

GPU = os.environ.get("VAST_GPU", "RTX_5090")
CPUS, RAM = (16, 30) if GPU == "RTX_5090" else (8, 16)
QUERY = (
    f"gpu_name={GPU} num_gpus=1 rentable=true verified=true reliability>0.98 cuda_vers>=13.0 "
    f"cpu_cores_effective>={CPUS} cpu_ram>={RAM} disk_space>=80 inet_down>=500"
)
IMAGE = "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04"
ENV = Path(__file__).resolve().parents[1] / os.environ.get("VAST_ENV", ".vast.env")
BOOT_TIMEOUT = 300


@dataclass(frozen=True, slots=True)
class Offer:
    id: int
    dph: float
    dlperf: float
    cpus: float
    where: str

    @property
    def value(self) -> float:
        return self.dlperf / self.dph


def vast(*args: str) -> object:
    out = subprocess.run(["vastai", *args, "--raw"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def offers() -> list[Offer]:
    raw = vast("search", "offers", QUERY)
    assert isinstance(raw, list)
    found = [
        Offer(o["id"], o["dph_total"], o["dlperf"], o["cpu_cores_effective"], o.get("geolocation") or "") for o in raw
    ]
    return sorted(found, key=lambda o: o.value, reverse=True)


def instance(iid: int) -> dict:
    raw = vast("show", "instance", str(iid))
    assert isinstance(raw, dict)
    return raw


def up() -> None:
    if ENV.exists():
        sys.exit(f"{ENV.name} exists; run `vast.sh down` first")
    for o in offers()[:5]:
        print(
            f"try {o.id}: ${o.dph:.3f}/h, DLPerf {o.dlperf:.0f} ({o.value:.0f}/$), {o.cpus:.0f} CPUs, {o.where}",
            flush=True,
        )
        made = vast(
            "create", "instance", str(o.id), "--image", IMAGE, "--disk", "80", "--ssh", "--direct", "--label", "ocrx"
        )
        assert isinstance(made, dict)
        iid = int(made["new_contract"])
        deadline = time.time() + BOOT_TIMEOUT
        while time.time() < deadline:
            i = instance(iid)
            if i.get("actual_status") == "running" and i.get("ssh_port"):
                key = os.environ.get("VAST_KEY", "$HOME/.ssh/id_ed25519")
                ENV.write_text(
                    f"VAST_ID={iid}\nVAST_HOST=root@{i['ssh_host']}\nVAST_PORT={i['ssh_port']}\nVAST_KEY={key}\n"
                )
                print(f"running: {iid} root@{i['ssh_host']}:{i['ssh_port']}, ${i['dph_total']:.3f}/h", flush=True)
                return
            time.sleep(10)
        print(f"{iid} did not start in {BOOT_TIMEOUT}s; destroying", flush=True)
        subprocess.run(["vastai", "destroy", "instance", str(iid), "-y"], check=True)
    sys.exit("no offer started")


if __name__ == "__main__":
    up()
